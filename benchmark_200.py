"""
200-case stress benchmark. Expected labels are fixed in this file, not tuned to the engine.
Run:  python -m tests.benchmark_200
"""
import sys, os
from collections import defaultdict

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from engine.analyzer import ConsensusAnalyzer, AGREE, CONTRADICT, RELATED, DIFFERENT  # noqa: E402

C = []


def add(cat, a, b, exp):
    C.append((cat, a, b, exp))


PEOPLE = [("Alice", "Bob"), ("Priya", "Rahul"), ("Maria", "John"), ("Chen", "Sara"), ("Omar", "Lina"),
          ("Tom", "Nina"), ("Arjun", "Meera"), ("Kofi", "Ana")]
VERBS = [("manages", "managed"), ("hired", "hired"), ("pays", "paid"), ("teaches", "taught"),
         ("sued", "sued"), ("defeated", "defeated"), ("trusts", "trusted")]
for p, q in PEOPLE:
    for v, _ in VERBS[:3]:
        add("reversal", f"{p} {v} {q}.", f"{q} {v} {p}.", CONTRADICT)
add("reversal", "Alice sued Bob.", "Bob sued Alice.", CONTRADICT)
add("reversal", "Priya defeated Rahul.", "Rahul defeated Priya.", CONTRADICT)

NEG = [
    ("Exercise improves health", "Exercise does not improve health"),
    ("The bridge is safe", "The bridge is not safe"),
    ("The drug is effective", "The drug is not effective"),
    ("The server is online", "The server is not online"),
    ("The contract is valid", "The contract is not valid"),
    ("The vaccine prevents infection", "The vaccine does not prevent infection"),
    ("The test passed", "The test did not pass"),
    ("The company is profitable", "The company is not profitable"),
    ("The law applies to minors", "The law does not apply to minors"),
    ("Water conducts electricity", "Water does not conduct electricity"),
    ("The flight was delayed", "The flight was not delayed"),
    ("Taxes are due on Friday", "Taxes are not due on Friday"),
]
for a, b in NEG:
    add("negation", a + ".", b + ".", CONTRADICT)
    add("negation", b + ".", a + ".", CONTRADICT)

for a, b in [
    ("The medicine is safe for children.", "It is false that the medicine is safe for children."),
    ("The result is correct.", "The result is incorrect."),
    ("The door is open.", "The door is never open."),
    ("The model works.", "The model doesn't work."),
    ("She approved the loan.", "She never approved the loan."),
    ("The policy covers flood damage.", "The policy does not cover flood damage."),
    ("He can swim.", "He cannot swim."),
    ("The seller accepts returns.", "The seller refuses returns."),
]:
    add("negation_variety", a, b, CONTRADICT)

NUM = [
    ("Water boils at 100 degrees Celsius at sea level.", "Water boils at 90 degrees Celsius at sea level."),
    ("The company was founded in 2005.", "The company was founded in 2010."),
    ("The model achieved 90 percent accuracy.", "The model achieved 60 percent accuracy."),
    ("The tower is 300 meters tall.", "The tower is 150 meters tall."),
    ("The loan interest rate is 8 percent.", "The loan interest rate is 12 percent."),
    ("The meeting starts at 9 AM.", "The meeting starts at 11 AM."),
    ("The package weighs 5 kilograms.", "The package weighs 8 kilograms."),
    ("The city has 2 million residents.", "The city has 5 million residents."),
    ("The phone costs 500 dollars.", "The phone costs 900 dollars."),
    ("The recommended dose is 20 mg.", "The recommended dose is 200 mg."),
    ("The war ended in 1945.", "The war ended in 1918."),
    ("The speed limit is 50 km/h.", "The speed limit is 80 km/h."),
    ("The survey found 70 percent of users were satisfied.", "The survey found 40 percent of users were satisfied."),
    ("The account holds 1000 rupees.", "The account holds 5000 rupees."),
    ("The exam has 40 questions.", "The exam has 60 questions."),
    ("The team has 11 players.", "The team has 9 players."),
    ("The project took 6 months.", "The project took 18 months."),
    ("The deadline is March 5.", "The deadline is March 25."),
    ("The road is 12 miles long.", "The road is 30 miles long."),
    ("Revenue grew by 15 percent.", "Revenue grew by 3 percent."),
]
for a, b in NUM:
    add("numeric_conflict", a, b, CONTRADICT)

for s in ["The sky is blue.", "Alice manages Bob.", "Water boils at 100 degrees Celsius.",
          "The company was founded in 2005.", "The bridge is not safe.", "Paris is the capital of France.",
          "The vaccine is safe for children.", "The meeting starts at 9 AM.", "Cats are mammals.",
          "THE EARTH ORBITS THE SUN."]:
    add("identical", s, s if not s.isupper() else s.lower(), AGREE)

ANT = [
    ("The policy increased unemployment.", "The policy decreased unemployment."),
    ("The law prohibits smoking indoors.", "The law permits smoking indoors."),
    ("Prices rose last quarter.", "Prices fell last quarter."),
    ("The court approved the merger.", "The court rejected the merger."),
    ("The temperature increased overnight.", "The temperature decreased overnight."),
    ("The bank accepted the application.", "The bank rejected the application."),
    ("The school allows phones in class.", "The school forbids phones in class."),
    ("Sales grew in the third quarter.", "Sales shrank in the third quarter."),
    ("The treatment improved symptoms.", "The treatment worsened symptoms."),
    ("The vaccine is safe for children.", "The vaccine poses serious risks to children."),
    ("The stock gained value today.", "The stock lost value today."),
    ("The team won the final.", "The team lost the final."),
    ("The door is locked.", "The door is unlocked."),
    ("The bridge is open to traffic.", "The bridge is closed to traffic."),
    ("The audit confirmed the figures.", "The audit disproved the figures."),
    ("He supports the proposal.", "He opposes the proposal."),
    ("The bill was passed by parliament.", "The bill was rejected by parliament."),
    ("The river is rising.", "The river is falling."),
    ("The firm hired more staff.", "The firm fired more staff."),
    ("The claim is true.", "The claim is false."),
]
for a, b in ANT:
    add("antonym", a, b, CONTRADICT)

add("scope", "Mango is yellow, but it is also red in Japan.", "Mango is yellow everywhere.", CONTRADICT)
add("scope", "Mango is yellow, but red varieties exist in Japan.", "Mango is usually yellow, though Japan has red varieties.", AGREE)
add("scope", "Birds can fly, but penguins cannot.", "All birds can fly.", CONTRADICT)
add("scope", "Birds can fly, but penguins cannot.", "Most birds can fly, though penguins cannot.", AGREE)
add("scope", "The law applies to everyone.", "The law applies to everyone except minors.", CONTRADICT)
add("scope", "Metals conduct electricity, but mercury is liquid at room temperature.", "Metals conduct electricity, though mercury is a liquid at room temperature.", AGREE)
add("scope", "The store is open daily.", "The store is open daily except Sundays.", CONTRADICT)
add("scope", "All students passed the exam.", "All students passed the exam except two.", CONTRADICT)

UNREL = [
    ("The Eiffel Tower is in Paris.", "The company reported a net profit of 4.2 million."),
    ("The stock market rose sharply today.", "Cats are popular pets in Japan."),
    ("Photosynthesis converts light into chemical energy.", "The treaty was signed in 1648."),
    ("The patient has a mild fever.", "The server crashed at midnight."),
    ("Mount Everest is the tallest mountain.", "The bank raised its interest rates."),
    ("Python is a programming language.", "The monsoon arrives in June."),
    ("Dolphins are mammals.", "The quarterly tax filing is due next week."),
    ("The recipe needs two eggs.", "The satellite entered orbit yesterday."),
    ("Shakespeare wrote Hamlet.", "The router uses WPA3 encryption."),
    ("The football match ended in a draw.", "Insulin regulates blood sugar."),
    ("The museum opens at 10 AM.", "Quantum computers use qubits."),
    ("Gold is a heavy metal.", "The mayor announced a new bus route."),
    ("The Nile flows north.", "The startup raised a seed round."),
    ("Bananas are rich in potassium.", "The constitution was amended in 1992."),
    ("The concert was sold out.", "Granite is an igneous rock."),
    ("The company earned 5 million in profit.", "The patient weighs 70 kilograms."),
    ("The stadium holds 50000 people.", "The loan has a 5 year term."),
    ("Rainfall was 50 millimeters in July.", "The model has 50 layers."),
    ("The building is 100 meters tall.", "The event lasted 100 minutes."),
    ("The company was founded in 2005.", "The company employs 2005 workers."),
]
for a, b in UNREL:
    add("unrelated", a, b, DIFFERENT)

for a, b in [
    ("The sky is not green.", "The invoice was not paid."),
    ("The road is not open.", "Dogs are not reptiles."),
    ("The test did not fail.", "The mountain is not volcanic."),
    ("The file is not encrypted.", "The soup is not hot."),
    ("The shop is not closed.", "The river does not freeze."),
]:
    add("negation_unrelated", a, b, DIFFERENT)

PARA = [
    ("The Earth revolves around the Sun.", "Earth orbits the Sun."),
    ("Water boils at 100 degrees Celsius.", "At sea level, water reaches its boiling point at 100 degrees Celsius."),
    ("The company acquired the startup.", "The startup was acquired by the company."),
    ("Alice manages Bob.", "Bob is managed by Alice."),
    ("The team launched the product.", "The product was launched by the team."),
    ("The cat sat on the mat.", "A cat was sitting on the mat."),
    ("Paris is the capital of France.", "The capital of France is Paris."),
    ("The doctor prescribed the medicine.", "The medicine was prescribed by the doctor."),
    ("The dog chased the ball.", "The ball was chased by the dog."),
    ("The firm hired Rahul.", "Rahul was hired by the firm."),
    ("Priya wrote the report.", "The report was written by Priya."),
    ("The bank approved the loan.", "The loan was approved by the bank."),
    ("Rainfall was heavy in July.", "July saw heavy rainfall."),
    ("Dolphins are mammals.", "Dolphins are marine mammals."),
    ("The meeting starts at 9 AM.", "The meeting begins at 9 AM."),
]
for a, b in PARA:
    add("paraphrase", a, b, AGREE)

MATH = [
    ("2x + 3 = 11, so x = 4", "Solving 2x + 3 = 11 gives x = 4", AGREE),
    ("2x + 3 = 11, so x = 4", "Solving 2x + 3 = 11 gives x = 5", CONTRADICT),
    ("3 + 4 * 2 = 11", "3 + 4 * 2 = 14", CONTRADICT),
    ("3 + 4 * 2 = 11", "The result of 3 + 4 * 2 is 11", AGREE),
    ("x^2 - 5x + 6 = 0, so x = 2 and x = 3", "The roots of x^2 - 5x + 6 = 0 are x = 3 and x = 2", AGREE),
    ("x^2 - 5x + 6 = 0, so x = 2 and x = 3", "x^2 - 5x + 6 = 0 gives x = 1 and x = 6", CONTRADICT),
    ("x^2 - 4 = 0, so x = 2 and x = -2", "x^2 - 4 = 0 gives x = -2 and x = 2", AGREE),
    ("x^2 - 4 = 0, so x = 2", "x^2 - 4 = 0, so x = 2 and x = -2", CONTRADICT),
    ("5 * 5 = 25", "5 squared is 25", AGREE),
    ("10 / 4 = 2.5", "10 / 4 = 2", CONTRADICT),
    ("The derivative of x^2 is 2x", "d/dx x^2 = 2x", AGREE),
    ("15 percent of 200 is 30", "15 percent of 200 is 35", CONTRADICT),
    ("y = 3x + 1 at x = 2 gives y = 7", "When x = 2, y = 3x + 1 = 7", AGREE),
    ("y = 3x + 1 at x = 2 gives y = 7", "When x = 2, y = 3x + 1 = 8", CONTRADICT),
    ("7 * 8 = 56", "7 * 8 = 54", CONTRADICT),
    ("100 - 37 = 63", "100 - 37 = 73", CONTRADICT),
    ("12 + 15 = 27", "12 + 15 = 27", AGREE),
    ("3x = 12, so x = 4", "3x = 12, so x = 6", CONTRADICT),
    ("x + 7 = 10, so x = 3", "x + 7 = 10 gives x = 3", AGREE),
    ("2^10 = 1024", "2^10 = 1000", CONTRADICT),
]
for a, b, e in MATH:
    add("math", a, b, e)

DOM = [
    ("The tribunal held the airline liable for its chatbot's misinformation.", "The tribunal held the airline not liable for its chatbot's misinformation.", CONTRADICT),
    ("The patient should take 500 mg twice daily.", "The patient should take 50 mg twice daily.", CONTRADICT),
    ("The applicant is eligible for the scheme.", "The applicant is not eligible for the scheme.", CONTRADICT),
    ("The applicant's income is below 250000 rupees.", "The applicant's income is above 250000 rupees.", CONTRADICT),
    ("The refund was issued to the customer.", "The refund was not issued to the customer.", CONTRADICT),
    ("Interest rates rose to 6 percent.", "Interest rates fell to 6 percent.", CONTRADICT),
    ("The defendant was found guilty.", "The defendant was found not guilty.", CONTRADICT),
    ("The loan was approved for Rahul.", "The loan was rejected for Rahul.", CONTRADICT),
    ("Aspirin reduces fever.", "Paracetamol reduces fever.", RELATED),
    ("The company acquired the startup.", "The company invested in the startup.", RELATED),
    ("The team launched the product.", "The team redesigned the product.", RELATED),
    ("Python is a programming language.", "Python was created by Guido van Rossum.", RELATED),
    ("The phone has a 6.1 inch screen.", "The phone has a 5000 mAh battery.", RELATED),
    ("The company is headquartered in Mumbai.", "The company was headquartered in Mumbai.", RELATED),
    ("The statement sent by the bank shows a balance of 5000 rupees.", "Quarterly profit at the firm was 5000 rupees.", DIFFERENT),
]
for a, b, e in DOM:
    add("domain", a, b, e)


def run():
    an = ConsensusAnalyzer()
    print(f"backend: {an.similarity_engine.backend} | cases: {len(C)}\n")
    stat = defaultdict(lambda: [0, 0])
    fails = []
    for cat, a, b, exp in C:
        got = an.compare_texts(a, b).label
        stat[cat][1] += 1
        if got == exp:
            stat[cat][0] += 1
        else:
            fails.append((cat, a, b, exp, got))
    for cat, (ok, n) in stat.items():
        print(f"{cat:20s} {ok:3d}/{n:<3d} {100*ok/n:6.1f}%")
    ok = sum(v[0] for v in stat.values())
    print(f"\nOVERALL {ok}/{len(C)} = {100*ok/len(C):.2f}%")
    false_agree = [f for f in fails if f[4] == AGREE]
    print(f"False AGREE (dangerous): {len(false_agree)}")
    for cat, a, b, exp, got in fails:
        print(f"[{cat}] exp={exp} got={got}\n   A: {a}\n   B: {b}")


if __name__ == "__main__":
    run()
