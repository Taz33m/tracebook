#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "engine.hpp"

namespace py = pybind11;
using namespace tracebook;

PYBIND11_MODULE(_tracebook_cpp, m) {
    m.attr("source_id") = TRACEBOOK_ADAPTER_SOURCE;
#ifdef TRACEBOOK_REVISION
    m.attr("revision") = TRACEBOOK_REVISION;
    m.attr("snapshot_id") = TRACEBOOK_SNAPSHOT;
#endif
    m.attr("name") = Book::name;
    m.attr("version") = Book::version;
    m.attr("lot_places") = Book::lot_places;

    py::enum_<Side>(m, "Side")
        .value("BUY", Side::Buy)
        .value("SELL", Side::Sell);
    py::enum_<Reject>(m, "Reject")
        .value("ORDER_NOT_ACTIVE", Reject::Inactive)
        .value("DUPLICATE_ORDER_ID", Reject::Duplicate)
        .value("INVALID_ORDER", Reject::InvalidOrder)
        .value("INVALID_REPLACEMENT", Reject::InvalidReplacement)
        .value("INVALID_CANCEL", Reject::InvalidCancel);

    py::class_<At>(m, "At")
        .def(py::init<Units, std::optional<Units>>());
    py::class_<Change>(m, "Change")
        .def(py::init<Units, std::optional<Units>, std::optional<Units>>());
    py::class_<Limit>(m, "Limit")
        .def(py::init<Units, Side, Units, Units, std::int64_t>())
        .def_readonly("id", &Limit::id)
        .def_readonly("side", &Limit::side)
        .def_readonly("ticks", &Limit::ticks)
        .def_readonly("lots", &Limit::lots)
        .def_readonly("owner", &Limit::owner);
    py::class_<Fill>(m, "Fill")
        .def_readonly("buy_id", &Fill::buy_id)
        .def_readonly("sell_id", &Fill::sell_id)
        .def_readonly("ticks", &Fill::ticks)
        .def_readonly("lots", &Fill::lots);

    py::class_<Book>(m, "Book")
        .def(py::init<const std::string&>())
        .def("submit", &Book::submit)
        .def("cancel", &Book::cancel)
        .def("reduce", &Book::reduce)
        .def("replace", &Book::replace)
        .def("clear", &Book::clear)
        .def("snapshot", &Book::snapshot);
}
