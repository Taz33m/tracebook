package starter;

import com.coralblocks.coralme.Order;
import com.coralblocks.coralme.OrderBook;
import com.coralblocks.coralme.OrderBookAdapter;
import com.coralblocks.coralme.OrderBookListenerExceptions;
import java.util.ArrayList;
import java.util.List;

public final class Engine extends OrderBookAdapter implements Book {
    public static final String NAME = "CoralME (starter)";
    public static final String VERSION = "1.11.7";
    public static final int LOT_PLACES = 6;

    private record Maker(long match, long id, Order.Side side, long lots, long ticks) {}

    private final OrderBook book;
    private final List<Fill> fills = new ArrayList<>();
    private long now;
    private Maker maker;
    private Reject rejection;
    private OrderBookListenerExceptions errors;

    public Engine(String symbol) {
        book = new OrderBook(symbol, () -> now, this, true);
    }

    private void begin(At at) {
        now = at.timestampNs() == null ? at.index() : at.timestampNs();
        fills.clear();
        rejection = null;
    }

    private Reply result() {
        if (errors != null) throw errors;
        if (maker != null) throw new IllegalStateException("missing taker callback");
        return new Reply(fills, rejection);
    }

    @Override
    public void onExceptionsThrown(OrderBook source, OrderBookListenerExceptions failures) {
        errors = failures;
    }

    @Override
    public void onOrderRejected(OrderBook source, long time, Order order, Order.RejectReason why) {
        rejection = why == Order.RejectReason.DUPLICATE_EXCHANGE_ORDER_ID
            ? Reject.DUPLICATE_ORDER_ID : Reject.INVALID_ORDER;
    }

    @Override
    public void onOrderExecuted(OrderBook source, long time, Order order, Order.ExecuteSide role,
                                long lots, long ticks, long executionId, long matchId) {
        // The pool may reuse an Order immediately. Copy the fields in the callback.
        if (role == Order.ExecuteSide.MAKER) {
            if (maker != null) throw new IllegalStateException("consecutive makers");
            maker = new Maker(matchId, order.getId(), order.getSide(), lots, ticks);
        } else {
            if (maker == null || maker.match() != matchId || maker.side() == order.getSide()
                    || maker.lots() != lots || maker.ticks() != ticks) {
                throw new IllegalStateException("inconsistent maker/taker callbacks");
            }
            long taker = order.getId();
            fills.add(maker.side().isBuy() ? new Fill(maker.id(), taker, ticks, lots)
                                           : new Fill(taker, maker.id(), ticks, lots));
            maker = null;
        }
    }

    @Override
    public Reply submit(Limit order, At at) {
        if (order.ticks() <= 0 || order.lots() <= 0) {
            return Reply.rejected(book.getOrder(order.id()) == null
                ? Reject.INVALID_ORDER : Reject.DUPLICATE_ORDER_ID);
        }
        begin(at);
        book.createLimit(order.owner(), Long.toString(order.id()), order.id(),
            Order.Side.valueOf(order.side().name()), order.lots(), order.ticks(), Order.TimeInForce.GTC);
        return result();
    }

    @Override
    public Reply cancel(long id, At at) {
        Order order = book.getOrder(id);
        if (order == null) return Reply.rejected(Reject.ORDER_NOT_ACTIVE);
        begin(at);
        order.cancel();
        return result();
    }

    @Override
    public Reply reduce(long id, long by, At at) {
        Order order = book.getOrder(id);
        if (order == null) return Reply.rejected(Reject.ORDER_NOT_ACTIVE);
        if (by <= 0 || by > order.getOpenSize()) return Reply.rejected(Reject.INVALID_ORDER);
        begin(at);
        order.cancel(by);
        return result();
    }

    @Override
    public Reply replace(Change change, At at) {
        Order order = book.getOrder(change.id());
        if (order == null) return Reply.rejected(Reject.ORDER_NOT_ACTIVE);
        long ticks = change.ticks() == null ? order.getPrice() : change.ticks();
        long lots = change.lots() == null ? order.getOpenSize() : change.lots();
        if (ticks <= 0 || lots <= 0) return Reply.rejected(Reject.INVALID_REPLACEMENT);
        Limit replacement = new Limit(change.id(), Side.valueOf(order.getSide().name()),
            ticks, lots, order.getClientId());
        Reply canceled = cancel(change.id(), at);
        if (!canceled.equals(Reply.applied())) throw new IllegalStateException("cancel failed");
        return submit(replacement, at);
    }

    @Override
    public Reply clear(At at) {
        begin(at);
        book.purge();
        return result();
    }

    @Override
    public List<Limit> snapshot() {
        var orders = new ArrayList<Limit>();
        for (var side : Side.values()) {
            var queue = book.iterator(Order.Side.valueOf(side.name()));
            while (queue.hasNext()) {
                var order = queue.next();
                orders.add(new Limit(order.getId(), side, order.getPrice(),
                    order.getOpenSize(), order.getClientId()));
            }
        }
        return orders;
    }
}
