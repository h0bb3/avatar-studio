#!/usr/bin/env python3
"""A blind panel: how old does each face look? Two families of models guess, and neither knows whose picture it is.

  python scripts/scans/age_panel.py pictures.json ages.json [--rounds 2]      pictures.json: {name: path}

Eight faces lie on a sheet under plain numbers, shuffled anew for every round. ages.json gets {name: {family: [ages]}};
run again it only adds what is missing. A guess leans on the others on the sheet by a few years, so compare two versions
only when both were in the same run. learn_age.py reads the ages of the scanned people from tmp/ava/ages.json: pictures of
people, and lists that say something about each of them, stay out of the repo.

Needs the command lines `agy` and `claude`, logged in. About 20 seconds a sheet, 14 sheets at once.
"""
import argparse
import concurrent.futures as cf
import json
import pathlib
import random
import re
import shutil
import subprocess
import tempfile

from PIL import Image, ImageDraw, ImageFont

SIZE, WIDE, HIGH = 8, 392, 470
PROMPT = ('Look at the picture sheet.jpg in this folder. It shows {n} faces, each with its number in the corner; some are photographs, some are drawn by a computer. '
          'For each, guess how old the person looks, in years: your honest first impression, as an exact whole number, each face for itself. '
          'Do not look at any other files and do not write any. Answer only with JSON: {{"1": age, ..., "{n}": age}}')
FAMILIES = {'gemini': (6, ['agy', '--model', 'gemini-4-neon-low', '--dangerously-skip-permissions', '--add-dir', '{dir}']),
            'claude': (8, ['claude', '--model', 'sonnet', '--allowedTools', 'Read', '--strict-mcp-config'])}


def sheet(files):
    out = Image.new('RGB', (4 * WIDE, -(-len(files) // 4) * HIGH)); draw = ImageDraw.Draw(out)
    for i, file in enumerate(files):
        im = Image.open(file).convert('RGB'); k = max(WIDE / im.width, HIGH / im.height); im = im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS)
        x, y, at = (im.width - WIDE) // 2, (im.height - HIGH) // 2, (i % 4 * WIDE, i // 4 * HIGH); out.paste(im.crop((x, y, x + WIDE, y + HIGH)), at)
        draw.rectangle((*at, at[0] + 34, at[1] + 30), fill='white'); draw.text((at[0] + 8, at[1] + 2), str(i + 1), fill='black', font=ImageFont.load_default(24))
    return out


def ask(family, names, pictures):
    folder = pathlib.Path(tempfile.mkdtemp(prefix='age-panel-'))
    try:
        sheet([pictures[n] for n in names]).save(folder / 'sheet.jpg', quality=93)
        command = [part.format(dir=folder) for part in FAMILIES[family][1]] + ['-p', PROMPT.format(n=len(names))]
        for _ in range(3):
            try:
                said = subprocess.run(command, cwd=folder, capture_output=True, text=True, timeout=100, stdin=subprocess.DEVNULL).stdout
                ages = {names[int(k) - 1]: float(v) for k, v in json.loads(re.findall(r'\{[^{}]*\}', said)[-1]).items()}
                if len(ages) == len(names):
                    return family, ages
            except (subprocess.TimeoutExpired, ValueError, IndexError) as e:
                print(family, 'gave no answer:', type(e).__name__, flush=True)
        return family, {}
    finally:
        shutil.rmtree(folder)


def main():
    p = argparse.ArgumentParser(); p.add_argument('pictures'); p.add_argument('ages', type=pathlib.Path); p.add_argument('--rounds', type=int, default=2); a = p.parse_args()
    pictures = json.loads(pathlib.Path(a.pictures).read_text()); ages = json.loads(a.ages.read_text()) if a.ages.exists() else {}
    calls = []
    for family, (workers, _) in FAMILIES.items():
        pool = cf.ThreadPoolExecutor(workers)
        for r in range(a.rounds):
            todo = [n for n in pictures if len(ages.get(n, {}).get(family, [])) <= r]; random.shuffle(todo); k = -(-len(todo) // SIZE)
            calls += [pool.submit(ask, family, todo[i::k], pictures) for i in range(k)]
    print(len(calls), 'sheets', flush=True)
    for call in cf.as_completed(calls):
        family, got = call.result()
        for name, age in got.items():
            ages.setdefault(name, {}).setdefault(family, []).append(age)
        a.ages.write_text(json.dumps(ages, indent=0))
    short = [n for n in pictures if any(len(ages.get(n, {}).get(f, [])) < a.rounds for f in FAMILIES)]
    print(len(pictures) - len(short), 'faces done', f'; run again for {len(short)}' if short else '')


if __name__ == '__main__':
    main()
