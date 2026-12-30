# Build and check a C++ matching engine

Start in an environment with Tracebook installed. Use CPython with development
headers and a C++17 compiler on Linux or macOS. The generated project pins
pybind11 3.0.1 as a build dependency. Generating a project requires no compiler.

```sh
tracebook scaffold cpp my-adapter
cd my-adapter
python -m pip install -r requirements.txt
python build.py
python test_engine.py Hooks.test_cancel
```

The last command should fail with `engine.hpp: implement Book::cancel`.
The [generated guide](../src/tracebook/scaffold/cpp/project/README.md) shows
how to implement one book per symbol. Rebuild, run `python test_engine.py`,
then run `tracebook doctor . --candidate python adapter.py`. The two test
commands exercise the C++ hooks directly and then through the existing
Python protocol server.

The [C++ interface](../src/tracebook/scaffold/cpp/project/native.hpp) takes
integer ticks and lots, preserves unsigned 64-bit order IDs and signed 64-bit
owners, and distinguishes an omitted change from zero. Prices snap using
binary64 division and nearest-even rounding. Lot conversion uses the decimal
text of each normalized event. Output precision only affects observations.
The adapter stops if a positive quantity cannot be represented or a native
response violates the wire model.

## Reproduce a real queue difference

The [Liquibook translation](../integrations/scaffold_cpp/liquibook.hpp)
connects [enewhuis/liquibook](https://github.com/enewhuis/liquibook/tree/c2bc8e6541e49c598a66f4b24fb740e8193816b8)
at commit `c2bc8e6541e49c598a66f4b24fb740e8193816b8`. Review the
[upstream license](https://github.com/enewhuis/liquibook/blob/c2bc8e6541e49c598a66f4b24fb740e8193816b8/license.txt)
and code before compiling. The native process runs with your permissions.
No upstream sources are bundled.

From the root of a Tracebook development checkout, use a local clone at
that revision. Install the build dependency as above. The following
[trial](../integrations/scaffold_cpp/trial.py) runs offline and expects a
new destination. Expect exit code **1** for the semantic difference. Exit
code **2** indicates a build, protocol or other operational failure.

```sh
export TRACEBOOK_LIQUIBOOK_CHECKOUT=/path/to/liquibook
work=$(mktemp -d)
python -m integrations.scaffold_cpp.trial "$TRACEBOOK_LIQUIBOOK_CHECKOUT" "$work/adapter"
```

The tested translation occupies **129 lines** in a single replacement
`engine.hpp`, including comments and blank lines. It uses native fill
callbacks and each price queue's open quantities. The bridge handles framing,
symbol routing, numeric conversion, hashing and the test runner. On macOS
arm64 with Apple Clang 21 and CPython 3.12.10, staging, compiling, running
the original eight checks and writing the failed qualification took 3.4 seconds. That
timing excludes writing the translation, downloading dependencies and
reviewing the engine.

The adapter passed 10 of the current 11 starter checks. At event 3 of `reduce`, doctor
reported `$.state.books[0].bids[0].order_id`, expected 1, observed 2.
Reproduce this directly using the [standalone probe](../integrations/scaffold_cpp/reduction.cpp)
with just the upstream headers and a C++ compiler.

```sh
c++ -std=c++17 -I "$TRACEBOOK_LIQUIBOOK_CHECKOUT/src" \
  integrations/scaffold_cpp/reduction.cpp -o "$work/reduction"
"$work/reduction"
```

| Step | First bid | Second bid |
| --- | --- | --- |
| Add bids 1 and 2 at 100 | ID 1, four units | ID 2, four units |
| Call `replace(first, -1)` | ID 2, four units | ID 1, three units |

The [public replace path](https://github.com/enewhuis/liquibook/blob/c2bc8e6541e49c598a66f4b24fb740e8193816b8/src/book/order_book.h#L507-L564)
removes and rematches the order. Tracebook's FIFO profile requires a partial
reduction to retain priority. This difference applies to mapping a decrement
onto that specific operation. The trial makes no claim about other APIs.

## Inspect the reduced trace

The pinned `fifo-limit-v1` qualification used suite v2, seed 42 and 25 requested
traces of 200 events each. It **failed**, passing 2 of 3 fixed cases. The first
generated trace stopped at event 171. The three-event reproducer adds two
asks at 100, then reduces the first by one. These commands should show the
same priority difference.

```sh
cd "$work/adapter"
python test_engine.py Hooks.test_reduction_priority
tracebook run qualification/reduced.jsonl --candidate python adapter.py
```

Two fresh builds produced byte-identical qualification directories. The same
files were observed on macOS with CPython 3.11.12 and 3.13.0 using Clang,
and with CPython 3.12.10 using GCC 15. On Tracebook 0.8.0 the failed
qualification ID was
`sha256:eed8987ea285759202d66f7152c881afea2d5c936eaeaa3bd6cecd6a2bae7f1b`.

## Scope and source checks

This trial uses six decimal places for lots and rejects sizes above
2,147,483,647 lots as unsupported. The pinned
[order tracker](https://github.com/enewhuis/liquibook/blob/c2bc8e6541e49c598a66f4b24fb740e8193816b8/src/book/order_tracker.h#L88-L101)
compares sizes using a signed `int`. Zero ticks would request a market order
so the translation rejects them for this limit profile. Replacement uses
validated cancel-and-new. It scans native queues by source ID on lookup.
The native decimal check submits three lots as `0.000003`, trades one
and observes a remaining quantity of `0.000002`. A size of `2147.483648`
exceeds the guard and stops the session with a translation error.

The trial checks Git HEAD and hashes all 24 files under `src/`. The observed
snapshot must match the independent Git export
`sha256:6d18d9c2b57f96673c2c3e54483a6fb183d02f0a39a6d15a7f72d4b6794507ba`.
The generated build accepts a pin for a header-only engine as follows.

```sh
python build.py --pin-headers "$INCLUDE_ROOT" book/order_book.h "$REVISION" "$SNAPSHOT"
```

Requesting a pinned rebuild removes the generated extension for this
interpreter first. If the build fails, fix the cause and rerun it before
starting the adapter. Keep separate directories to compare two revisions.

The build checks the include tree before and after compilation, requires the
named header in the compiler dependency list and embeds both pins. The trial
independently requires the engine name, revision and snapshot during each
handshake. The generic build relies on the caller for the reviewed revision.
It assumes trusted sources and toolchains. It does not verify separate
libraries. Rebuild when any external dependency changes.

To run the optional integration tests from the Tracebook checkout, keep
`TRACEBOOK_LIQUIBOOK_CHECKOUT` set and run the following.

```sh
TRACEBOOK_TEST_SCAFFOLD_CPP=1 python -m pytest tests/test_scaffold_cpp*.py
```
