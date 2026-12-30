#pragma once

#include <cstdint>
#include <optional>
#include <variant>
#include <vector>

namespace tracebook {

using Units = std::uint64_t;

enum class Side { Buy, Sell };

struct At {
    Units index;  // One-based event index, including rejected commands.
    std::optional<Units> timestamp_ns;
};

// Zero ticks or lots on input request an invalid-order rejection.
struct Limit {
    Units id;
    Side side;
    Units ticks;
    Units lots;
    std::int64_t owner;
};

// The new absolute size replaces the current remainder. Omission keeps it.
struct Change {
    Units id;
    std::optional<Units> ticks;
    std::optional<Units> lots;
};

struct Fill {
    Units buy_id;
    Units sell_id;
    Units ticks;
    Units lots;
};

enum class Reject {
    Inactive,
    Duplicate,
    InvalidOrder,
    InvalidReplacement,
    InvalidCancel
};

// Report actual executions in order, or a semantic rejection. Throw an
// exception for unexpected native errors or unsupported translations.
using Fills = std::vector<Fill>;
using Reply = std::variant<Fills, Reject>;
using Queue = std::vector<Limit>;

}  // namespace tracebook
