import com.coralblocks.coralme.Order;
import com.coralblocks.coralme.OrderBook;

/** Probe the raw API without the translation or Python bridge. */
public final class Boundary {
    public static void main(String[] args) {
        var book = new OrderBook("NATIVE", true);
        book.createLimit(7, "1", 1, Order.Side.BUY, 4, 0L, Order.TimeInForce.GTC);
        System.out.println("Zero ticks rested = " + (book.getOrder(1) != null));
        book.purge();

        book.createLimit(7, "2", 2, Order.Side.BUY, 4, 100L, Order.TimeInForce.GTC);
        book.getOrder(2).cancel(5);
        System.out.println("Active after removing five of four = " + (book.getOrder(2) != null));
    }
}
