# Connect a Java FIFO book

Use JDK 17 or newer and the Python environment with Tracebook installed.
Set `JAVA_HOME` to a JDK matching Python's CPU architecture. JPype loads
the JVM into the adapter process. The direct Java checks work without it.

```sh
python -m pip install -r requirements.txt
python build.py
java -cp adapter.jar starter.Checks cancel
```

Expect `Engine.java: implement cancel` from the last command. Start with
[Engine.java](Engine.java). Set `NAME`, `VERSION` and `LOT_PLACES`, store
one native book per symbol, and implement `snapshot` and `submit`.
Rebuild and compare the first resting order.

```sh
python build.py
java -cp adapter.jar starter.Checks snapshot submit
tracebook run checks/limit.jsonl --candidate python adapter.py
```

To link an existing engine, put its JARs in `lib/` or pass
`--sources ../engine/src/main/java` to the build. Repeat `--sources` for
dependencies. Rebuild after each change. The protocol launcher verifies the
manifest, compiled classes, local Java files, libraries and all Java files
in `--sources` trees. Keep those trees available. Their relative locations
are in `.tracebook-sources.json` alongside the JAR.

Run `python build.py --help` for optional source pins. A pinned rebuild
removes the old JAR before validating the new pin. For a Git checkout,
supply its current HEAD and a clean source tree. An export outside Git
reports only its checked snapshot by default. Pass `--declared-revision`
only after independently verifying the exported revision. The build
record marks this revision as caller-declared.

[Book.java](Book.java) defines the typed inputs. All integers fit a signed
`long`. The adapter rounds prices to ticks and requires positive quantities
to fit the exact native lot grid. One unit is `10^LOT_PLACES` lots.

| Hook | Native observation |
| --- | --- |
| `submit` | Return `Reply.applied()` for acceptance without trades, or every fill in execution order using source IDs and maker prices. |
| `snapshot` | Read native open orders in price and FIFO order with remaining lots and original owners. |
| `cancel` | Return `Reply.rejected(Reject.ORDER_NOT_ACTIVE)` for inactive IDs. |
| `reduce` | Remove the stated lots. Test priority on a partial reduction. |
| `replace` | New size is absolute. Keep omitted fields (`null`). Validate before changing priority and return crossing fills. |
| `clear` | Reset this symbol only. |

Reject nonpositive ticks or lots on submission or replacement, and
nonpositive reduction quantities. An omitted replacement field is
`null`. Preserve actual native differences. Throw exceptions for
operational failures.
Use stderr for diagnostics. Tracebook owns stdout, framing and hashing.
This starter supports FIFO limits without self-trade prevention.

```sh
java -cp adapter.jar starter.Checks
tracebook doctor . --candidate python adapter.py
```
