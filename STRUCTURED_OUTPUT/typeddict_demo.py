from typing import TypedDict

class Person(TypedDict):

    name: str
    age: int


# when you hover on 'name' it says that name takes atr value
# new_person: Person = {'name': 'Alice', 'age': 30}

# though we give str as age it doesn't give error but just warns that integer has to be given
new_person: Person = {'name': 'Alice', 'age': '30'}
print(new_person)