import re

with open('camera.py', 'r', encoding='utf-8') as f:
    content = f.read()

content = content.replace('“', '"').replace('”', '"')
content = content.replace('‘', "'").replace('’', "'")
content = content.replace('—', '-').replace('–', '-')
content = content.replace('×', 'x')

try:
    compile(content, 'camera.py', 'exec')
    with open('camera.py', 'w', encoding='utf-8') as f:
        f.write(content)
    print("Fixed camera.py successfully!")
except SyntaxError as e:
    print(f"SyntaxError after replacement: {e}")
