from pathlib import Path

EXTENSIONS = [
    '.txt', '.md', '.csv', '.json', '.xml', '.yaml', '.yml', '.ini', '.cfg', '.log',
    '.pdf', '.docx', '.doc', '.pptx', '.ppt', '.xlsx', '.xls', '.odt', '.ods', '.odp',
    '.py', '.pyw', '.js', '.ts', '.java', '.kt', '.c', '.cpp', '.h', '.hpp', '.cs', '.go', '.rs', '.php', '.rb', '.swift', '.scala', '.sh', '.bash', '.zsh', '.ps1', '.html', '.htm', '.css', '.scss', '.sql'
]

TEXT_TEMPLATES = {
    '.json': '{"message": "placeholder"}\n',
    '.xml': '<root>placeholder</root>\n',
    '.csv': 'col1,col2\nvalue1,value2\n',
    '.yaml': 'message: placeholder\n',
    '.yml': 'message: placeholder\n',
    '.html': '<!doctype html>\n<html><body>placeholder</body></html>\n',
    '.htm': '<html><body>placeholder</body></html>\n',
    '.css': 'body { color: red; }\n',
    '.scss': '$color: red; body { color: $color; }\n',
    '.sql': 'SELECT 1;\n',
    '.sh': '#!/bin/sh\necho "placeholder"\n',
    '.bash': '#!/bin/sh\necho "placeholder"\n',
    '.zsh': '#!/bin/sh\necho "placeholder"\n',
    '.ps1': 'Write-Host "placeholder"\n',
    '.py': 'print("placeholder")\n',
    '.pyw': 'print("placeholder")\n',
    '.js': 'console.log("placeholder");\n',
    '.ts': 'console.log("placeholder");\n',
    '.java': 'public class Sample { public static void main(String[] args) { System.out.println("placeholder"); } }\n',
    '.kt': 'fun main() { println("placeholder") }\n',
    '.c': '#include <stdio.h>\nint main(){printf("placeholder\\n");return 0;}\n',
    '.cpp': '#include <iostream>\nint main(){std::cout<<"placeholder"<<std::endl;return 0;}\n',
    '.h': '/* placeholder header */\n',
    '.hpp': '/* placeholder header */\n',
    '.cs': 'using System; class Program { static void Main() { Console.WriteLine("placeholder"); } }\n',
    '.go': 'package main\nimport "fmt"\nfunc main(){fmt.Println("placeholder")}\n',
    '.rs': 'fn main(){println!("placeholder");}\n',
    '.php': '<?php echo "placeholder"; ?>\n',
    '.rb': 'puts "placeholder"\n',
    '.swift': 'print("placeholder")\n',
    '.scala': 'object Sample extends App { println("placeholder") }\n',
    '.md': '# Placeholder\nThis is a placeholder markdown file.\n',
    '.log': '2026-04-13 00:00:00 placeholder log entry\n',
    '.ini': '[placeholder]\nvalue=1\n',
    '.cfg': '[placeholder]\nvalue=1\n',
}

BINARY_EXTENSIONS = {'.pdf', '.docx', '.doc', '.pptx', '.ppt', '.xlsx', '.xls', '.odt', '.ods', '.odp'}

def create_placeholder_files():
    test_dir = Path(__file__).parent / 'Test'
    test_dir.mkdir(parents=True, exist_ok=True)

    for ext in EXTENSIONS:
        file_path = test_dir / f'sample{ext}'
        if file_path.exists():
            continue

        if ext in BINARY_EXTENSIONS:
            file_path.write_bytes(f'Placeholder for {ext}'.encode('utf-8'))
        else:
            text = TEXT_TEMPLATES.get(ext, f'Placeholder file for extension {ext}\n')
            file_path.write_text(text, encoding='utf-8')

    print(f'Created {len(EXTENSIONS)} sample files in {test_dir}')

if __name__ == '__main__':
    create_placeholder_files()
