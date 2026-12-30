package starter;

import java.util.List;

public final class Engine implements Book {
    public static final String NAME = "unbound";
    public static final String VERSION = "development";
    public static final int LOT_PLACES = 12;

    public Engine(String symbol) {
        // Create one empty native book. Override close() if it owns resources.
    }

    @Override
    public Reply submit(Limit order, At at) {
        // Return Reply.applied() or every native fill in execution order.
        throw new UnsupportedOperationException("Engine.java: implement submit");
    }

    @Override
    public Reply cancel(long id, At at) {
        // Return Reply.rejected(Reject.ORDER_NOT_ACTIVE) for an inactive ID.
        throw new UnsupportedOperationException("Engine.java: implement cancel");
    }

    @Override
    public Reply reduce(long id, long by, At at) {
        // Decrement the remaining lots, preserving priority.
        throw new UnsupportedOperationException("Engine.java: implement reduce");
    }

    @Override
    public Reply replace(Change change, At at) {
        // Validate before changing an order. Size is absolute when supplied.
        throw new UnsupportedOperationException("Engine.java: implement replace");
    }

    @Override
    public Reply clear(At at) {
        // Reset this symbol only.
        throw new UnsupportedOperationException("Engine.java: implement clear");
    }

    @Override
    public List<Limit> snapshot() {
        // Read resting orders with their current size in native price and FIFO order.
        throw new UnsupportedOperationException("Engine.java: implement snapshot");
    }
}
