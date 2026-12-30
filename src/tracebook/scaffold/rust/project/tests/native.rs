//! Run these checks independently with `cargo test --test native <name>`.
use tracebook_adapter::engine::{Book, NAME, VERSION};
use tracebook_adapter::{At, Change, Execution, Fill, Limit, Reason, Reply, Side};

fn book() -> Book {
    Book::open("ABC").expect("open native ABC book")
}

fn at(index: u64) -> At {
    At {
        index,
        timestamp_ns: Some(index * 100),
    }
}

const BUY: Limit = Limit {
    id: 31,
    side: Side::Buy,
    ticks: 101,
    lots: 2_000_000_000_000,
    owner: 8,
};

fn applied(reply: Reply) {
    assert_eq!(reply.unwrap(), Execution::Applied(vec![]));
}

fn rejected(reply: Reply, expected: Reason) {
    match reply.unwrap() {
        Execution::Rejected(reason, _) => assert_eq!(reason, expected),
        other => panic!("expected {expected:?}, received {other:?}"),
    }
}

#[test]
fn identity() {
    assert!(
        !NAME.trim().is_empty() && NAME != "unfinished-engine",
        "set NAME in src/engine.rs"
    );
    assert!(
        !VERSION.trim().is_empty() && VERSION != "unknown",
        "set VERSION in src/engine.rs"
    );
}

#[test]
fn submit() {
    let mut book = book();
    applied(book.submit(BUY, at(1)));
    assert_eq!(book.snapshot().unwrap(), [BUY]);
}

#[test]
fn snapshot() {
    let book = book();
    assert!(
        book.snapshot().unwrap().is_empty(),
        "new books must be empty"
    );
}

#[test]
fn cancel() {
    let mut book = book();
    rejected(book.cancel(BUY.id, at(1)), Reason::Inactive);
    applied(book.submit(BUY, at(2)));
    applied(book.cancel(BUY.id, at(3)));
    assert!(book.snapshot().unwrap().is_empty());
}

#[test]
fn reduce() {
    let mut book = book();
    // A half-sized decrement cannot distinguish "remove by" from "set to".
    let by = BUY.lots / 4;
    rejected(book.reduce(BUY.id, by, at(1)), Reason::Inactive);
    applied(book.submit(BUY, at(2)));
    applied(book.reduce(BUY.id, by, at(3)));
    let reduced = Limit {
        lots: BUY.lots - by,
        ..BUY
    };
    assert_eq!(
        book.snapshot().unwrap(),
        [reduced],
        "Book::reduce takes a decrement"
    );
    rejected(book.reduce(BUY.id, BUY.lots, at(4)), Reason::InvalidOrder);
    assert_eq!(
        book.snapshot().unwrap(),
        [reduced],
        "over-reduction mutated the order"
    );
    applied(book.reduce(BUY.id, reduced.lots, at(5)));
    assert!(book.snapshot().unwrap().is_empty());
    rejected(book.cancel(BUY.id, at(6)), Reason::Inactive);
}

#[test]
fn replace() {
    let mut book = book();
    let change = Change {
        id: BUY.id,
        ticks: Some(110),
        lots: None,
    };
    rejected(book.replace(change, at(1)), Reason::Inactive);
    applied(book.submit(BUY, at(2)));
    applied(book.replace(change, at(3)));
    assert_eq!(book.snapshot().unwrap(), [Limit { ticks: 110, ..BUY }]);
}

#[test]
fn clear() {
    let mut book = book();
    applied(book.clear(at(1)));
    applied(book.submit(BUY, at(2)));
    applied(book.clear(at(3)));
    assert!(book.snapshot().unwrap().is_empty());
}

#[test]
fn trade_priority() {
    let mut book = book();
    let later = Limit {
        id: 2,
        owner: 11,
        ..BUY
    };
    applied(book.submit(BUY, at(1)));
    applied(book.submit(later, at(2)));

    let one = BUY.lots / 2;
    applied(book.reduce(BUY.id, one, at(3)));
    let sell = Limit {
        id: 9,
        side: Side::Sell,
        ticks: BUY.ticks - 1,
        lots: one / 2,
        owner: 42,
    };
    let first_fill = Fill {
        buy_id: BUY.id,
        sell_id: sell.id,
        ticks: BUY.ticks,
        lots: sell.lots,
    };
    assert_eq!(
        book.submit(sell, at(4)).unwrap(),
        Execution::Applied(vec![first_fill]),
        "Book::submit must report maker price and source IDs after a reduction"
    );
    let partial = Limit {
        lots: one / 2,
        ..BUY
    };
    assert_eq!(
        book.snapshot().unwrap(),
        [partial, later],
        "partial fill changed FIFO order"
    );

    let change = Change {
        id: BUY.id,
        ticks: None,
        lots: Some(one),
    };
    applied(book.replace(change, at(5)));
    assert_eq!(
        book.snapshot().unwrap(),
        [later, Limit { lots: one, ..BUY }],
        "Book::replace must lose priority even when only quantity changes"
    );
    let sweep = Limit {
        id: 10,
        lots: later.lots + one,
        ..sell
    };
    let fill = Fill {
        sell_id: sweep.id,
        lots: one,
        ..first_fill
    };
    assert_eq!(
        book.submit(sweep, at(6)).unwrap(),
        Execution::Applied(vec![
            Fill {
                buy_id: later.id,
                lots: later.lots,
                ..fill
            },
            fill
        ]),
        "report every fill in the native execution order"
    );
    assert!(book.snapshot().unwrap().is_empty());
}
