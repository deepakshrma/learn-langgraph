# Python Complete Cheat Sheet

A comprehensive, all-in-one reference guide for Python 3.x.

---

## 1. Basics & Data Types

```python
# Comments start with a hash (#)
"""
Multi-line strings (often used as docstrings)
can span multiple lines.
"""

# Variables & Basic Types
x = 10               # int
pi = 3.14159         # float
name = "Alice"       # str
is_valid = True      # bool (True / False)
empty = None         # NoneType

# Type Checking & Casting
type(x)              # <class 'int'>
str(100)             # "100"
int("42")            # 42
float("3.14")        # 3.14
bool(0)              # False (0, "", [], {}, None are falsy)

# Input / Output
user_input = input("Enter something: ")
print("Hello", name, sep=", ", end="!\n")
print(f"F-string: {name} is {x} years old. Pi is {pi:.2f}")
```

---

## 2. Operators

```python
# Arithmetic
a, b = 10, 3
a + b   # 13 (Addition)
a - b   # 7  (Subtraction)
a * b   # 30 (Multiplication)
a / b   # 3.333... (Float Division)
a // b  # 3  (Floor/Integer Division)
a % b   # 1  (Modulo / Remainder)
a ** b  # 1000 (Exponentiation)

# Comparison (Returns bool)
a == b  # Equal
a != b  # Not equal
a > b   # Greater than
a < b   # Less than
a >= b  # Greater than or equal
a <= b  # Less than or equal

# Logical
True and False  # False
True or False   # True
not True        # False

# Identity & Membership
x is None       # Checks memory identity
x is not None
'a' in 'apple'  # True
5 not in [1, 2] # True

# Walrus Operator (Python 3.8+) - Assign & return value
if (n := len("hello")) > 3:
    print(f"Length is {n}")
```

---

## 3. Strings

```python
s = "  Hello, Python!  "

s.strip()                # "Hello, Python!" (removes whitespace)
s.lower() / s.upper()    # "  hello, python!  " / "  HELLO, PYTHON!  "
s.replace("Python", "World")
s.split(",")             # ['  Hello', ' Python!  ']
"-".join(["a", "b", "c"])# "a-b-c"
s.startswith("  He")     # True
s.endswith("!  ")        # True
s.find("Python")         # 9 (returns -1 if not found)

# Slicing: string[start:stop:step]
text = "ABCDEFG"
text[0]      # 'A'
text[-1]     # 'G'
text[1:4]    # 'BCD'
text[::2]    # 'ACEG'
text[::-1]   # 'GFEDCBA' (Reverse string)
```

---

## 4. Data Structures

### Lists (Ordered, Mutable, Allows Duplicates)

```python
nums = [1, 2, 3, 4]
nums.append(5)           # Add to end
nums.insert(0, 0)        # Insert at index 0
nums.extend([6, 7])      # Merge another list
val = nums.pop()         # Remove & return last item (or pop(index))
nums.remove(3)           # Remove first occurrence of value 3
nums.sort(reverse=False) # Sort in-place
sorted_nums = sorted(nums) # Return new sorted list
nums.reverse()           # Reverse in-place
len(nums)                # Length
```

### Tuples (Ordered, Immutable, Allows Duplicates)

```python
coords = (10, 20)
x, y = coords            # Tuple unpacking
a, *rest = (1, 2, 3, 4)  # a=1, rest=[2, 3, 4]
single = (42,)           # Comma is required for single-element tuple
```

### Dictionaries (Key-Value Pairs, Mutable, Ordered since 3.7)

```python
user = {"name": "Alice", "age": 30}
user["email"] = "a@b.com"       # Add / Update
user.get("phone", "N/A")        # Safe get with default value
del user["age"]                 # Delete key
val = user.pop("email", None)   # Remove & return

# Iteration
for k in user.keys(): pass
for v in user.values(): pass
for k, v in user.items():
    print(f"{k}: {v}")

# Merge dicts (Python 3.9+)
merged = {"a": 1} | {"b": 2}
```

### Sets (Unordered, Mutable, Unique Elements)

```python
s1 = {1, 2, 3}
s2 = {3, 4, 5}
s1.add(4)
s1.discard(10)     # Safe remove (no error if missing)

s1 | s2            # Union: {1, 2, 3, 4, 5}
s1 & s2            # Intersection: {3, 4}
s1 - s2            # Difference: {1, 2}
s1 ^ s2            # Symmetric difference: {1, 2, 5}
```

---

## 5. Control Flow

```python
# If / Elif / Else
score = 85
if score >= 90:
    grade = "A"
elif score >= 80:
    grade = "B"
else:
    grade = "C"

# Ternary Expression
status = "Pass" if score >= 50 else "Fail"

# Structural Pattern Matching (Python 3.10+)
match status:
    case "Pass":
        print("Good job!")
    case "Fail":
        print("Try again.")
    case _:
        print("Unknown")

# For Loops
for i in range(0, 10, 2):   # 0, 2, 4, 6, 8
    if i == 4: continue     # Skip iteration
    if i == 8: break        # Exit loop
    print(i)

for idx, val in enumerate(["a", "b"]):
    print(idx, val)

for a, b in zip([1, 2], ["x", "y"]):
    print(a, b)

# While Loop
count = 0
while count < 5:
    count += 1
```

---

## 6. Comprehensions

```python
# List Comprehension
squares = [x**2 for x in range(10) if x % 2 == 0]

# Dict Comprehension
sq_dict = {x: x**2 for x in range(5)}

# Set Comprehension
unique_len = {len(w) for w in ["hi", "hello", "hey"]}

# Generator Expression (Memory efficient, lazy evaluation)
gen = (x**2 for x in range(1_000_000))
next(gen)  # 0
```

---

## 7. Functions

```python
def greet(name: str, greeting: str = "Hello") -> str:
    """Function with type hints, default arg, and docstring."""
    return f"{greeting}, {name}!"

# *args (tuple of positional args) & **kwargs (dict of keyword args)
def flex_func(*args, **kwargs):
    print("Args:", args)
    print("Kwargs:", kwargs)

# Lambda (Anonymous functions)
add = lambda x, y: x + y
pairs = [(1, 'b'), (2, 'a')]
pairs.sort(key=lambda item: item[1])

# Useful Built-ins
list(map(lambda x: x * 2, [1, 2, 3]))      # [2, 4, 6]
list(filter(lambda x: x > 1, [1, 2, 3]))   # [2, 3]
any([False, True, False])                  # True
all([True, True, False])                   # False
```

---

## 8. Object-Oriented Programming (OOP)

```python
from dataclasses import dataclass

class Animal:
    species = "Unknown"  # Class attribute

    def __init__(self, name: str):
        self.name = name  # Instance attribute

    def speak(self) -> str:
        return "..."

    def __str__(self) -> str:
        return f"Animal({self.name})"

    @classmethod
    def get_species(cls):
        return cls.species

    @staticmethod
    def info():
        return "Animals are living organisms."

class Dog(Animal):
    species = "Canine"

    def __init__(self, name: str, breed: str):
        super().__init__(name)
        self.breed = breed

    def speak(self) -> str:
        return "Woof!"

# Dataclasses (Python 3.7+) - Auto-generates __init__, __repr__, __eq__
@dataclass
class Point:
    x: float
    y: float
    z: float = 0.0
```

---

## 9. Error Handling

```python
try:
    result = 10 / 0
except ZeroDivisionError as e:
    print(f"Cannot divide by zero: {e}")
except (ValueError, TypeError):
    print("Invalid value or type")
else:
    print("Runs only if no exception occurred")
finally:
    print("Always runs (cleanup)")

# Raising Exceptions
if result < 0:
    raise ValueError("Result must be non-negative")
```

---

## 10. File I/O & JSON

```python
from pathlib import Path
import json

# Reading & Writing Text Files
with open("example.txt", "w", encoding="utf-8") as f:
    f.write("Hello, file!\n")

with open("example.txt", "r", encoding="utf-8") as f:
    content = f.read()        # Read entire file
    # lines = f.readlines()   # Read as list of lines

# JSON
data = {"name": "Alice", "scores": [95, 88]}
json_str = json.dumps(data, indent=2)
parsed = json.loads(json_str)

# Pathlib (Modern path handling)
p = Path("folder/file.txt")
p.exists()
p.parent
p.suffix   # '.txt'
p.stem     # 'file'
```

---

## 11. Advanced Python

### Decorators

```python
import functools

def my_decorator(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        print("Before call")
        result = func(*args, **kwargs)
        print("After call")
        return result
    return wrapper

@my_decorator
def say_hi():
    print("Hi!")
```

### Generators

```python
def countdown(n):
    while n > 0:
        yield n
        n -= 1

for num in countdown(3):
    print(num)  # 3, 2, 1
```

### Context Managers

```python
class MyContext:
    def __enter__(self):
        print("Entering...")
        return self
    def __exit__(self, exc_type, exc_val, exc_tb):
        print("Exiting...")

with MyContext() as ctx:
    print("Inside block")
```

### Async / Await (Concurrency)

```python
import asyncio

async def fetch_data():
    await asyncio.sleep(1)
    return "Data loaded"

async def main():
    results = await asyncio.gather(fetch_data(), fetch_data())
    print(results)

# asyncio.run(main())
```

---

## 12. Common Standard Library Modules

| Module            | Purpose                                                        |
| :---------------- | :------------------------------------------------------------- |
| `os` / `sys`      | Operating system interfaces, env vars, CLI args (`sys.argv`)   |
| `pathlib`         | Object-oriented filesystem paths                               |
| `datetime`        | Dates, times, and timedeltas                                   |
| `math` / `random` | Mathematical functions and random number generation            |
| `collections`     | `Counter`, `defaultdict`, `deque`, `namedtuple`                |
| `itertools`       | Fast looping helpers (`chain`, `combinations`, `permutations`) |
| `functools`       | `lru_cache`, `partial`, `reduce`                               |
| `re`              | Regular expressions (`re.search`, `re.findall`, `re.sub`)      |
| `json` / `csv`    | Serialization and parsing                                      |
| `unittest`        | Built-in testing framework                                     |
| `logging`         | Flexible event logging                                         |
| `typing`          | Type hints (`Optional`, `Union`, `Any`, `Callable`)            |

---

## 13. Virtual Environments & Pip (CLI)

```bash
# Create virtual environment
python -m venv .venv

# Activate (macOS/Linux)
source .venv/bin/activate

# Activate (Windows)
.venv\Scripts\activate

# Package management
pip install package_name
pip freeze > requirements.txt
pip install -r requirements.txt
```
