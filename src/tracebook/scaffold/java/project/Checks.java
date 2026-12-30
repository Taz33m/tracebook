package starter;

import static starter.Book.*;
import static starter.Book.Reject.*;
import static starter.Book.Reply.*;
import static starter.Book.Side.*;

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Objects;
import java.util.function.Consumer;

/** Direct native smoke tests. Run java -cp adapter.jar starter.Checks cancel */
public final class Checks {
    private static final Limit BID = new Limit(31, BUY, 100, 4, -7);

    private static At at(long index) {
        return new At(index, index * 100);
    }

    private static void expect(Object actual, Object expected) {
        if (!Objects.equals(actual, expected)) {
            throw new AssertionError("expected " + expected + ", observed " + actual);
        }
    }

    private static void submit(Book book, Limit order, long index) {
        expect(book.submit(order, at(index)), applied());
    }

    private static void checkSubmit(Book book) {
        submit(book, BID, 1);
        expect(book.snapshot(), List.of(BID));
        var duplicate = new Limit(31, BUY, 100, 9, 88);
        expect(book.submit(duplicate, at(2)), rejected(DUPLICATE_ORDER_ID));
        var resting = new java.util.ArrayList<>(List.of(BID));
        long index = 2;
        for (var invalid : List.of(
                new Limit(1, SELL, 0, 1, 4),
                new Limit(2, SELL, 100, 0, 4),
                new Limit(3, SELL, -1, 1, 4),
                new Limit(4, SELL, 100, -1, 4))) {
            expect(book.submit(invalid, at(++index)), rejected(INVALID_ORDER));
            expect(book.snapshot(), resting);
            // A rejected order neither mutates the queue nor reserves its ID.
            var retry = new Limit(invalid.id(), BUY, 100, 1, invalid.owner());
            submit(book, retry, ++index);
            resting.add(retry);
            expect(book.snapshot(), resting);
        }
    }

    private static void checkCancel(Book book) {
        expect(book.cancel(31, at(1)), rejected(ORDER_NOT_ACTIVE));
        expect(book.snapshot(), List.of());
        submit(book, BID, 2);
        expect(book.cancel(31, at(3)), applied());
        expect(book.snapshot(), List.of());
        expect(book.cancel(31, at(4)), rejected(ORDER_NOT_ACTIVE));
    }

    private static void checkReduce(Book book) {
        expect(book.reduce(31, 1, at(1)), rejected(ORDER_NOT_ACTIVE));
        submit(book, BID, 2);
        expect(book.reduce(31, 1, at(3)), applied());
        var reduced = new Limit(31, BUY, 100, 3, -7);
        expect(book.snapshot(), List.of(reduced));
        expect(book.reduce(31, 4, at(4)), rejected(INVALID_ORDER));
        expect(book.snapshot(), List.of(reduced));
        expect(book.reduce(31, 0, at(5)), rejected(INVALID_ORDER));
        expect(book.reduce(31, -1, at(6)), rejected(INVALID_ORDER));
        expect(book.snapshot(), List.of(reduced));
        expect(book.reduce(31, 3, at(7)), applied());
        expect(book.snapshot(), List.of());
    }

    private static void checkReplace(Book book) {
        var change = new Change(31, null, 5L);
        expect(book.replace(change, at(1)), rejected(ORDER_NOT_ACTIVE));
        submit(book, BID, 2);
        expect(book.replace(new Change(31, 0L, null), at(3)), rejected(INVALID_REPLACEMENT));
        expect(book.replace(new Change(31, null, 0L), at(4)), rejected(INVALID_REPLACEMENT));
        expect(book.snapshot(), List.of(BID));
        expect(book.replace(new Change(31, -1L, null), at(5)), rejected(INVALID_REPLACEMENT));
        expect(book.snapshot(), List.of(BID));
        expect(book.replace(new Change(31, null, -1L), at(6)), rejected(INVALID_REPLACEMENT));
        expect(book.snapshot(), List.of(BID));
        expect(book.replace(change, at(7)), applied());
        expect(book.snapshot(), List.of(new Limit(31, BUY, 100, 5, -7)));
    }

    private static void checkPriority(Book book) {
        submit(book, BID, 1);
        var peer = new Limit(2, BUY, 100, 4, 55);
        submit(book, peer, 2);
        expect(book.reduce(31, 1, at(3)), applied());
        expect(book.snapshot(), List.of(new Limit(31, BUY, 100, 3, -7), peer));
        expect(book.submit(new Limit(4, SELL, 99, 1, 3), at(4)),
            applied(new Fill(31, 4, 100, 1)));
        expect(book.snapshot(), List.of(new Limit(31, BUY, 100, 2, -7), peer));

        expect(book.replace(new Change(31, null, 3L), at(5)), applied());
        expect(book.submit(new Limit(5, SELL, 90, 7, 2), at(6)),
            applied(new Fill(2, 5, 100, 4), new Fill(31, 5, 100, 3)));
        expect(book.snapshot(), List.of());
    }

    private static void checkCrossing(Book book) {
        submit(book, BID, 1);
        submit(book, new Limit(9, SELL, 101, 2, 11), 2);
        expect(book.replace(new Change(31, 102L, null), at(3)),
            applied(new Fill(31, 9, 101, 2)));
        expect(book.replace(new Change(31, 105L, null), at(4)), applied());
        expect(book.snapshot(), List.of(new Limit(31, BUY, 105, 2, -7)));
    }

    public static void main(String[] args) {
        var checks = new LinkedHashMap<String, Consumer<Book>>();
        checks.put("identity", book -> {
            if (Engine.NAME.isBlank() || Engine.NAME.equals("unbound")
                    || Engine.VERSION.isBlank() || Engine.VERSION.equals("development")) {
                throw new AssertionError("set NAME and VERSION in Engine.java");
            }
        });
        checks.put("snapshot", book -> expect(book.snapshot(), List.of()));
        checks.put("submit", Checks::checkSubmit);
        checks.put("cancel", Checks::checkCancel);
        checks.put("reduce", Checks::checkReduce);
        checks.put("replace", Checks::checkReplace);
        checks.put("priority", Checks::checkPriority);
        checks.put("crossing", Checks::checkCrossing);
        checks.put("clear", book -> {
            expect(book.clear(at(1)), applied());
            submit(book, BID, 2);
            expect(book.clear(at(3)), applied());
            expect(book.snapshot(), List.of());
        });

        int failures = 0;
        for (String name : args.length == 0 ? checks.keySet() : List.of(args)) {
            if (!checks.containsKey(name)) {
                System.err.println("Unknown check " + name + ". Choose from " + checks.keySet());
                System.exit(2);
            }
            try (var book = new Engine("TEST")) {
                checks.get(name).accept(book);
            } catch (RuntimeException | AssertionError error) {
                System.err.println("FAIL " + name + "  " + error);
                failures++;
                continue;
            }
            System.out.println("PASS " + name);
        }
        if (failures != 0) System.exit(1);
    }
}
