#pragma once

#include "native.hpp"
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <book/order_book.h>

namespace tracebook {

struct Entry {
    Limit order;
    bool is_buy() const { return order.side == Side::Buy; }
    Units price() const { return order.ticks; }
    Units stop_price() const { return 0; }
    Units order_qty() const { return order.lots; }
};

using Ptr = std::shared_ptr<Entry>;

class Market final : public liquibook::book::OrderBook<Ptr> {
    Fills fills;
    std::optional<Reject> failure;

    void on_fill(const Ptr& taker, const Ptr& maker, Units lots, Units ticks,
                 bool, bool) override {
        auto first = taker->order.id;
        auto second = maker->order.id;
        if (!taker->is_buy()) std::swap(first, second);
        fills.push_back({first, second, ticks, lots});
    }

    void on_reject(const Ptr&, const char*) override { failure = Reject::InvalidOrder; }
    void on_cancel_reject(const Ptr&, const char*) override { failure = Reject::Inactive; }
    void on_replace_reject(const Ptr&, const char*) override { failure = Reject::InvalidOrder; }

public:
    using OrderBook::OrderBook;

    Reply reply() {
        if (failure) {
            if (!fills.empty()) throw std::runtime_error("rejection with fills");
            return *std::exchange(failure, std::nullopt);
        }
        return std::exchange(fills, Fills{});
    }

    std::optional<Tracker> lookup(Units id) const {
        for (auto side : {&bids(), &asks()})
            for (const auto& [price, tracker] : *side)
                if (tracker.ptr()->order.id == id) return tracker;
        return std::nullopt;
    }
};

class Book {
    Market market;

    // Liquibook uses a signed int internally to compare open quantity on reduction.
    static void check_size(Units lots) {
        if (lots > std::numeric_limits<int>::max())
            throw std::runtime_error("size exceeds Liquibook reduction range");
    }

public:
    static constexpr auto name = "Liquibook (public replace)";
    static constexpr auto version = "c2bc8e6541e4";
    static constexpr unsigned lot_places = 6;

    explicit Book(const std::string& symbol) : market(symbol) {}

    Reply submit(Limit order, At) {
        if (market.lookup(order.id)) return Reject::Duplicate;
        if (!order.ticks || !order.lots) return Reject::InvalidOrder;
        check_size(order.lots);
        market.add(std::make_shared<Entry>(Entry{order}));
        return market.reply();
    }

    Reply cancel(Units id, At) {
        auto tracker = market.lookup(id);
        if (!tracker) return Reject::Inactive;
        market.cancel(tracker->ptr());
        return market.reply();
    }

    Reply reduce(Units id, Units by, At) {
        auto tracker = market.lookup(id);
        if (!tracker) return Reject::Inactive;
        if (by > tracker->open_qty()) return Reject::InvalidOrder;
        market.replace(tracker->ptr(), -static_cast<std::int64_t>(by));
        return market.reply();
    }

    Reply replace(Change change, At at) {
        auto tracker = market.lookup(change.id);
        if (!tracker) return Reject::Inactive;
        auto order = tracker->ptr()->order;
        order.ticks = change.ticks.value_or(order.ticks);
        order.lots = change.lots.value_or(tracker->open_qty());
        if (!order.ticks || !order.lots) return Reject::InvalidReplacement;
        check_size(order.lots);
        auto reply = cancel(order.id, at);
        if (auto error = std::get_if<Reject>(&reply)) return *error;
        if (!std::get<Fills>(reply).empty()) throw std::runtime_error("fill on cancel");
        return submit(order, at);
    }

    Reply clear(At) {
        market = Market(market.symbol());
        return Fills{};
    }

    Queue snapshot() const {
        Queue queue;
        for (auto side : {&market.bids(), &market.asks()}) {
            for (const auto& [price, tracker] : *side) {
                auto order = tracker.ptr()->order;
                order.lots = tracker.open_qty();
                queue.push_back(order);
            }
        }
        return queue;
    }
};

}  // namespace tracebook
