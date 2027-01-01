# Files saved by skops v0.16.0

The schemas (`schema.json`) of files saved with `skops.io.dumps` by skops
v0.16.0, the last release which wrote protocol 2. `test_persist_old.py` loads
them, and changes them to check that the protocol 2 readers refuse what a
malicious file could put in their place.

Each file holds the object named in `gen_v016_fixtures` below; none of them
needs a binary member. To write them again, run this with a checkout of the
v0.16.0 tag (with its `skops/_version.py`) as `<tree>`:

```python
import io, json, operator, sys
from collections import defaultdict
from datetime import timedelta, timezone
from functools import partial
from pathlib import Path
from zipfile import ZipFile
from zoneinfo import ZoneInfo

sys.path.insert(0, "<tree>")
import numpy as np
import skops
from skops.io import dumps

assert skops.__version__ == "0.16.0"
binary = partial(int, base=2)
binary.name = "binary"
objects = {
    "dict": {1: "a", 2: [3.5, None], "s": (1, 2)},
    "defaultdict": defaultdict(list, {"a": [1]}),
    "partial": binary,
    "itemgetter": operator.itemgetter(1),
    "timezone": timezone(timedelta(hours=2)),
    "generator": np.random.default_rng(42),
    "zoneinfo": ZoneInfo("UTC"),
    "slice": slice(1, None, 2),
    "set": {1, 2},
}
for name, obj in objects.items():
    with ZipFile(io.BytesIO(dumps(obj))) as zip_file:
        schema = json.loads(zip_file.read("schema.json"))
    Path(f"{name}.json").write_text(json.dumps(schema, indent=1, sort_keys=True) + "\n")
```
