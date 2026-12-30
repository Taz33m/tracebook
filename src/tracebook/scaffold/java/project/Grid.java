package starter;

import java.math.BigDecimal;

/** Convert normalized event values into machine integers and back. */
public final class Grid {
    private final BigDecimal tick;
    private final int places;

    public Grid(String tickSize, int places) {
        tick = new BigDecimal(tickSize);
        if (!(tick.doubleValue() > 0) || !Double.isFinite(tick.doubleValue())) {
            throw new IllegalArgumentException("tick size must be positive and finite");
        }
        if (places < 0 || places > 18) {
            throw new IllegalArgumentException("Engine.LOT_PLACES must be between 0 and 18");
        }
        this.places = places;
    }

    public long ticks(double price) {
        if (!Double.isFinite(price)) throw new IllegalArgumentException("non-finite price");
        if (price <= 0) return 0;  // Preserve invalid requests for native rejection.
        double count = Math.rint(price / tick.doubleValue());
        if (count >= 0x1p63) throw new IllegalArgumentException("price exceeds long tick range");
        return (long) count;
    }

    public long lots(String quantity) {
        BigDecimal value = new BigDecimal(quantity);
        if (value.signum() <= 0) return 0;
        try {
            return value.movePointRight(places).longValueExact();
        } catch (ArithmeticException error) {
            throw new IllegalArgumentException(
                "quantity " + quantity + " does not fit the signed long lot grid at "
                    + places + " decimal places", error);
        }
    }

    public String price(long ticks) {
        if (ticks <= 0) throw new IllegalArgumentException("native ticks must be positive");
        return tick.multiply(BigDecimal.valueOf(ticks)).toPlainString();
    }

    public String quantity(long lots) {
        if (lots <= 0) throw new IllegalArgumentException("native lots must be positive");
        return BigDecimal.valueOf(lots, places).toPlainString();
    }
}
