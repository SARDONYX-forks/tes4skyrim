"""List the runtime DLL's own words, for the translations: `tes_runtime/runtime_texts.json`.

The runtime shows a game's words from its settings (`GMST.txt`) and words of its own by settings that no game
has, `sRuntime...`, with the English beside each in the source. This reads them from there.
See: docs/commentary/morrowind_runtime.md#runtime-own-texts
"""
import json
import re
from pathlib import Path

#: The project's folder, and the runtime in it.
ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / 'tes_runtime'
TARGET = RUNTIME / 'runtime_texts.json'

#: A setting of the runtime's own and the English after it, as the source has them: `"sRuntimeX", "English"`.
_PAIR = re.compile(r'"(sRuntime\w+)",\s*"((?:[^"\\]|\\.)*)"')


def read_texts() -> dict:
    """{setting: English} of every word the runtime's source shows, sorted."""
    found = {}
    for path in sorted(RUNTIME.glob('*/**/*.cpp')):
        for name, english in _PAIR.findall(path.read_text(encoding='utf-8')):
            english = json.loads(f'"{english}"')
            if found.setdefault(name, english) != english:
                raise ValueError(f'{path.name}: {name} is "{english}" here and "{found[name]}" elsewhere')
    return dict(sorted(found.items()))


def rendered() -> str:
    """The file's text."""
    return json.dumps(read_texts(), ensure_ascii=False, indent=2) + '\n'


if __name__ == '__main__':
    TARGET.write_text(rendered(), encoding='utf-8', newline='\n')
    print(f'{TARGET}: {len(read_texts())} texts')
