// A public Liquibook reduction with no Tracebook adapter or Python runtime.
// Compile with c++ -std=c++17 -I /path/to/liquibook/src reduction.cpp -o reduction
#include <cstdint>
#include <iostream>
#include <book/order_book.h>

struct Bid {
    int id;
    bool is_buy() const { return true; }
    std::uint64_t price() const { return 100; }
    std::uint64_t stop_price() const { return 0; }
    std::uint64_t order_qty() const { return 4; }
};

int main() {
    Bid first{1}, second{2};
    liquibook::book::OrderBook<Bid*> book("TEST");
    auto show = [&] {
        for (const auto& [price, tracker] : book.bids())
            std::cout << tracker.ptr()->id << " x " << tracker.open_qty() << '\n';
    };
    book.add(&first);
    book.add(&second);
    std::cout << "Before\n";
    show();
    book.replace(&first, -1);
    std::cout << "After\n";
    show();
}
