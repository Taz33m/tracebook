package starter;

import java.util.List;
import java.util.Objects;

/** One independent native book per symbol. All sizes and prices use integer units. */
public interface Book extends AutoCloseable {
    enum Side { BUY, SELL }

    record At(long index, Long timestampNs) {}

    record Limit(long id, Side side, long ticks, long lots, long owner) {
        public Limit {
            Objects.requireNonNull(side, "side");
        }
    }

    // An omitted field is null. Zero is a supplied, invalid value.
    record Change(long id, Long ticks, Long lots) {}

    record Fill(long buyId, long sellId, long ticks, long lots) {}

    enum Reject {
        ORDER_NOT_ACTIVE, DUPLICATE_ORDER_ID, INVALID_ORDER,
        INVALID_REPLACEMENT, INVALID_CANCEL
    }

    record Reply(List<Fill> fills, Reject rejection) {
        public Reply {
            fills = List.copyOf(fills);
            if (rejection != null && !fills.isEmpty()) {
                throw new IllegalArgumentException("rejected command reported trades");
            }
        }

        public static Reply applied(Fill... fills) {
            return new Reply(List.of(fills), null);
        }

        public static Reply rejected(Reject reason) {
            return new Reply(List.of(), Objects.requireNonNull(reason, "reason"));
        }
    }

    Reply submit(Limit order, At at);
    Reply cancel(long id, At at);
    Reply reduce(long id, long by, At at);
    Reply replace(Change change, At at);
    Reply clear(At at);
    List<Limit> snapshot();

    @Override
    default void close() {}
}
