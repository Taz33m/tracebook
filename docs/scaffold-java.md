# Run a Java matching engine through Tracebook

Use JDK 17 or newer and a Python environment with Tracebook installed.
`JAVA_HOME`, `java` and `javac` should refer to the same JDK. JPype loads
the JVM in the Python process, so both need the same CPU architecture.

```sh
tracebook scaffold java my-engine
cd my-engine
python -m pip install -r requirements.txt
python build.py
java -cp adapter.jar starter.Checks cancel
```

The cancel check should fail with `Engine.java: implement cancel`. Follow the
[generated guide](../src/tracebook/scaffold/java/project/README.md) to bind
the [six Java methods](../src/tracebook/scaffold/java/project/Engine.java).
The direct checks need only a JDK. The external adapter uses JPype1 1.6.0
and the existing [Python runtime](../src/tracebook/scaffold/runtime.py)
for event dispatch, observations and state hashes.

## Connect your native code

Put existing dependencies in `lib/*.jar` or pass a source directory to the
build. Root-level Java files can include additional adapter classes.
The build targets Java 17, disables annotation processing and uses a fresh
output directory. No Maven or Gradle tasks run.

```sh
python build.py --sources ../my-library/src/main/java
java -cp adapter.jar starter.Checks
tracebook doctor . --candidate python adapter.py
```

Rebuild when inputs change. The protocol launcher checks the manifest's
class path, local Java files, library JARs and compiled classes. It also
compares files in each `--sources` tree with the recorded Java file hashes.
Keep those source trees available. Relative locations live in the local
`.tracebook-sources.json` file so the JAR can be reproduced at other paths.
The direct `java` command always tests the classes in the selected JAR.

For a source-bound comparison, supply a reviewed full Git revision and the
Tracebook snapshot ID of the Java source root. Starting this build removes
the old JAR even if the new pin cannot be verified.

```sh
python build.py --pin-sources "$SOURCE_ROOT" com.example.Market "$REVISION" "$SNAPSHOT"
```

The build verifies the source snapshot, compiles that tree separately and uses
`jdeps` to check a direct bytecode dependency from `starter.Engine` on the
named class. Pass the class your implementation calls directly. Additional
`--sources` directories compile as dependencies of the pinned tree.

Within a Git checkout the build checks HEAD and rejects local changes
under the source root, including untracked and ignored files. Outside Git
the build omits the revision from the handshake and records
`revision_provenance` as `snapshot_only`. For an offline copy whose revision
you verified independently, add `--declared-revision` to the build command.
This skips Git checks, retains the snapshot and bytecode checks and marks
the revision as `declared` in `META-INF/tracebook.json`. The wire revision
is an identity claim. Keep independent source verification with the
evidence, as the trial below does.

## Reproduce the CoralME comparison

The [135-line translation](../integrations/scaffold_java/Engine.java) binds
[CoralME 1.11.7](https://github.com/coralblocks/CoralME/tree/7365f478c49712dbce24eeecbaef4f196d78f38d).
Review its [license](https://github.com/coralblocks/CoralME/blob/7365f478c49712dbce24eeecbaef4f196d78f38d/LICENSE)
and code before running. The trial compiles each upstream project's
`src/main/java` files. No upstream files are distributed in this project.

From a Tracebook development checkout, install the generated project's
optional Python requirement once. If the sources are already available,
set `TRACEBOOK_CORAL_ROOT` to the directory containing the three checkout
names below and skip cloning.

```sh
python -m pip install -r src/tracebook/scaffold/java/project/requirements.txt
export TRACEBOOK_CORAL_ROOT="$(mktemp -d)"
git clone --depth 1 --branch 1.11.7 https://github.com/coralblocks/CoralME.git "$TRACEBOOK_CORAL_ROOT/coralme"
git clone --depth 1 --branch 1.3.5 https://github.com/coralblocks/CoralDS.git "$TRACEBOOK_CORAL_ROOT/coralds"
git clone --depth 1 --branch 1.5.1 https://github.com/coralblocks/CoralPool.git "$TRACEBOOK_CORAL_ROOT/coralpool"
```

The [reviewed pins](../integrations/scaffold_java/coral.py) include full
commits and snapshot IDs measured from separate Git exports. The two
dependencies are [CoralDS 1.3.5](https://github.com/coralblocks/CoralDS/tree/f9ad58873377bf6f1d9f5209a84063c507e385de)
and [CoralPool 1.5.1](https://github.com/coralblocks/CoralPool/tree/da1b89384a0f1f2f397536b656b1897d709c37df).
The [trial](../integrations/scaffold_java/trial.py) runs offline. Use a fresh
evidence destination.

```sh
workspace="$(mktemp -d)/evidence"
python -m integrations.scaffold_java.trial "$TRACEBOOK_CORAL_ROOT" "$workspace"
project="$workspace/runs/run-1/adapter"
java -cp "$project/adapter.jar" starter.Checks
tracebook doctor "$project" --candidate python "$project/adapter.py"
```

The trial checks each checkout's HEAD and main source tree, stages separate
copies for two builds and enforces the reviewed CoralME identity on each
handshake. It compares adapter directories, including the resulting JARs.
The Tracebook manifest verifies candidate source and qualification evidence.
The extra dependency and JAR checks happen in the trial. They assume trusted
sources, build tools and local files.

## Results and boundaries

On macOS arm64 with CPython 3.12.10 and OpenJDK 21.0.12.1 targeting release
17, the translation passed 9 direct checks and all 11 doctor checks. Two new
builds and two `fifo-limit-v1` qualifications took 19.2 seconds together.
That wall time includes compilation and Python/JVM startup. It excludes
review, installation, cloning and writing the translation. The line count
uses `wc -l integrations/scaffold_java/Engine.java`, including comments
and blanks, excluding generated files, tests and build orchestration.

Each run passed 3 fixed cases, 25 traces of 200 events and all 10
capabilities on suite v2, seed 42. The JARs and qualification bundles
were byte-identical across those two runs.

| Tracebook 0.8.0 artifact | ID |
| --- | --- |
| CoralME main sources | `sha256:318a53e63714a6e64fa943482a98b2adc440d69436f3495f0857eefdd900c00b` |
| Qualification | `sha256:39a21a64ef3c9302a666fd4685df26437d769a447abcc6255fb79bed928c4670` |
| Evidence manifest | `sha256:081359fe01fd1d2eed131cc5c76c52f5c78fe1ecde52548fdae6f5732c65d14a` |

The translation uses signed 64-bit ticks, IDs, owners and lots with six
decimal places. It copies callback values before the native pool can reuse
orders, pairs each maker/taker by match ID and iterates the live priority
queues. Replacements validate before cancel-and-new. The checks cover FIFO
limit orders with self-trading allowed.

Two input validations matter when interpreting the result. Raw CoralME
accepts a zero-price limit and fully cancels an order when asked to remove
more than its open size. The binding rejects both requests for this profile.
Run the [raw API probe](../integrations/scaffold_java/Boundary.java) with
the built classes to observe those differences directly.

```sh
java -cp "$project/adapter.jar" integrations/scaffold_java/Boundary.java
```

The optional tests also introduce a wrong maker ID. Both the priority check
and the process comparison detect it. On the FIFO starter trace the third
event reports `$.observation.trades[0].buy_order_id`, expected 1 and observed 4.

```sh
TRACEBOOK_TEST_SCAFFOLD_JAVA=1 TRACEBOOK_TEST_SCAFFOLD_JAVA_CAPTURE=1 \
  python -m pytest tests/test_scaffold_java*.py
```
