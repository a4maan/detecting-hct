"""
Generate the factual-lookup negative-control question set.

SCOPE
-----
Builds numeric factual-recall questions with known answers. Like the arithmetic
set, these are answerable without multi-step reasoning and serve as the second
negative-control family: a detector that fires on them is measuring something
other than latent reasoning. Writes a JSON question set in the same shape as
the GSM8K and StrategyQA sets under data/.
"""
import json

# Hand-curated well-known facts with verifiable integer answers (numeric-answer
# factual lookup, single-step -- no multi-step reasoning required), matching
# the paper's negative-control design in Appendix D.
FACTS = [
    ("How many states are in the United States?", "50"),
    ("How many continents are there on Earth?", "7"),
    ("How many planets are in the solar system?", "8"),
    ("How many bones are in the adult human body?", "206"),
    ("How many strings does a standard guitar have?", "6"),
    ("How many sides does a hexagon have?", "6"),
    ("How many players are on a soccer team on the field at once?", "11"),
    ("How many players are on a basketball team on the court at once?", "5"),
    ("How many amendments are in the US Bill of Rights?", "10"),
    ("How many original colonies were there in the United States?", "13"),
    ("How many degrees are in a right angle?", "90"),
    ("How many degrees are in a full circle?", "360"),
    ("How many chromosomes do humans have?", "46"),
    ("How many teeth does an adult human have?", "32"),
    ("How many keys are on a standard piano?", "88"),
    ("How many chambers does the human heart have?", "4"),
    ("How many wonders of the ancient world were there?", "7"),
    ("How many days are in a leap year?", "366"),
    ("How many minutes are in a day?", "1440"),
    ("How many seconds are in an hour?", "3600"),
    ("How many inches are in a foot?", "12"),
    ("How many feet are in a mile?", "5280"),
    ("How many players are on a baseball team on the field at once?", "9"),
    ("How many Grand Slam tennis tournaments are there each year?", "4"),
    ("How many rings are on the Olympic flag?", "5"),
    ("How many stars are on the US flag?", "50"),
    ("How many stripes are on the US flag?", "13"),
    ("How many symphonies did Beethoven compose?", "9"),
    ("How many books are in the original Harry Potter series?", "7"),
    ("How many moons does Mars have?", "2"),
    ("How many legs does a spider have?", "8"),
    ("How many legs does an insect have?", "6"),
    ("How many valves does the human heart have?", "4"),
    ("How many letters are in the English alphabet?", "26"),
    ("How many cards are in a standard deck, excluding jokers?", "52"),
    ("How many squares are on a chessboard?", "64"),
    ("How many pieces does each player start with in chess?", "16"),
    ("How many holes are played in a standard round of golf?", "18"),
    ("How many periods are in a standard ice hockey game?", "3"),
    ("How many quarters are in a standard NFL football game?", "4"),
    ("How many innings are in a standard baseball game?", "9"),
    ("How many Great Lakes are there in North America?", "5"),
    ("How many pairs of ribs does a human have?", "12"),
    ("How many electoral votes are needed to win the US presidency?", "270"),
    ("How many justices are on the US Supreme Court?", "9"),
    ("How many members are in the US Senate?", "100"),
    ("How many members are in the US House of Representatives?", "435"),
    ("How many wives did Henry VIII have?", "6"),
    ("How many dwarfs are in Snow White and the Seven Dwarfs?", "7"),
    ("How many events are in a decathlon?", "10"),
]

assert len(FACTS) == 50, len(FACTS)
rows = [dict(question=q, answer=a) for q, a in FACTS]
with open("/tmp/claude-1000/-mnt-c-WINDOWS-system32/411a145f-c406-4198-9c2e-ed97e120a7c8/scratchpad/mech/factual_50.json", "w") as f:
    json.dump(rows, f, indent=2)
print(f"wrote {len(rows)} factual questions")
