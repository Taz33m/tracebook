#pragma once

#include "native.hpp"
#include <stdexcept>
#include <string>

namespace tracebook {

class Book {
public:
    static constexpr auto name = "unbound";
    static constexpr auto version = "development";
    static constexpr unsigned lot_places = 12;  // One lot is 10^-12 units.

    // A fresh native book per symbol. Store its state here.
    explicit Book(const std::string& symbol) {}

    Reply submit(Limit order, At at) {
        // Return Fills{} when accepted without trades. Preserve source IDs.
        throw std::logic_error("engine.hpp: implement Book::submit");
    }

    Reply cancel(Units id, At at) {
        // Return Reject::Inactive for an unknown order.
        throw std::logic_error("engine.hpp: implement Book::cancel");
    }

    Reply reduce(Units id, Units by, At at) {
        // Remove by lots and preserve priority for a partial reduction.
        throw std::logic_error("engine.hpp: implement Book::reduce");
    }

    Reply replace(Change change, At at) {
        // Validate before losing priority. Report any immediate fills.
        throw std::logic_error("engine.hpp: implement Book::replace");
    }

    Reply clear(At at) {
        // Reset only this symbol.
        throw std::logic_error("engine.hpp: implement Book::clear");
    }

    Queue snapshot() const {
        // Return active orders with native remainders in price/FIFO order.
        throw std::logic_error("engine.hpp: implement Book::snapshot");
    }
};

}  // namespace tracebook
