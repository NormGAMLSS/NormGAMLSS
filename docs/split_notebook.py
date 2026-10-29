import nbformat
import json
import re
import os
from pathlib import Path

# Output types that hold text (images are left alone)
TEXT_MIME_TYPES = ('text/plain', 'text/html', 'text/markdown', 'text/latex')


def shorten_local_paths(notebook_path="tutorial.ipynb"):
    """
    Shorten machine-specific paths in the stored outputs of a notebook, so the
    repository and the published book do not show local folders. Code and
    markdown cells are never changed, only outputs:

        <repository folder>/gamlss_python/x.py  ->  gamlss_python/x.py
        /any/path/site-packages/nilearn/...     ->  .../site-packages/nilearn/...
        <home folder>/nilearn_data/             ->  ~/nilearn_data/

    The folders are worked out on the machine that runs this script. The file
    is rewritten in the same JSON layout, so only the shortened text changes.
    Returns the number of outputs that were changed.
    """
    repo_root = str(Path(__file__).resolve().parent.parent)
    home = os.path.expanduser('~').rstrip('/')
    # (text that must be present, pattern, replacement); the pattern only
    # starts at the beginning of a path, which keeps it fast on long outputs
    rules = [
        ('/site-packages/', re.compile(r'(?<![^\s"\'<>()])/[^\s"\'<>()]*?/site-packages/'),
         '.../site-packages/'),
        (repo_root + '/', re.compile(re.escape(repo_root + '/')), ''),
    ]
    if home and home != '/':
        rules.append((home + '/', re.compile(re.escape(home) + r'(?=/)'), '~'))

    def clean(text):
        for marker, pattern, replacement in rules:
            if marker in text:
                text = pattern.sub(replacement, text)
        return text

    def clean_field(value):
        if isinstance(value, list):
            return [clean(v) for v in value]
        return clean(value)

    with open(notebook_path, 'r', encoding='utf-8') as f:
        nb = json.load(f)

    n_changed = 0
    for cell in nb['cells']:
        for output in cell.get('outputs', []):
            before = json.dumps(output, sort_keys=True)
            if 'text' in output:
                output['text'] = clean_field(output['text'])
            if 'traceback' in output:
                output['traceback'] = clean_field(output['traceback'])
            for mime in TEXT_MIME_TYPES:
                if mime in output.get('data', {}):
                    output['data'][mime] = clean_field(output['data'][mime])
            n_changed += json.dumps(output, sort_keys=True) != before

    if n_changed:
        with open(notebook_path, 'w', encoding='utf-8') as f:
            f.write(json.dumps(nb, indent=1, ensure_ascii=False) + '\n')
    return n_changed


def split_notebook_by_tags(notebook_path="tutorial.ipynb", output_dir="notebooks"):
    """
    Split a Jupyter notebook into multiple notebooks based on markdown tags.
    Tags should be in format: (tag-name)=
    """
    
    # Create output directory if it doesn't exist
    Path(output_dir).mkdir(exist_ok=True)
    
    # Check what files already exist in the output directory
    existing_files = set()
    if os.path.exists(output_dir):
        existing_files = {f for f in os.listdir(output_dir) if f.endswith('.ipynb')}
    
    # Read the main notebook
    with open(notebook_path, 'r', encoding='utf-8') as f:
        nb = nbformat.read(f, as_version=4)
    
    # Find all section start points
    sections = []
    current_section = None
    
    for i, cell in enumerate(nb.cells):
        if cell.cell_type == 'markdown':
            # Look for tags in format (tag-name)=
            source = ''.join(cell.source) if isinstance(cell.source, list) else cell.source
            tag_match = re.search(r'\(([^)]+)\)=', source)
            
            if tag_match:
                # Save previous section if exists
                if current_section:
                    current_section['end_idx'] = i
                    sections.append(current_section)
                
                # Start new section
                tag_name = tag_match.group(1)
                # Get the title from the next line (should be # Title)
                title_match = re.search(r'#\s+(.+)', source)
                title = title_match.group(1) if title_match else tag_name.replace('-', ' ').title()
                
                current_section = {
                    'tag': tag_name,
                    'title': title,
                    'start_idx': i,
                    'filename': f"{tag_name.replace('-', '_')}.ipynb"
                }
    
    # Don't forget the last section
    if current_section:
        current_section['end_idx'] = len(nb.cells)
        sections.append(current_section)
    
    # Create individual notebooks
    created_files = []
    new_files = []
    
    for section in sections:
        # Create new notebook
        new_nb = nbformat.v4.new_notebook()
        new_nb.metadata = nb.metadata.copy()
        
        # Copy cells for this section
        section_cells = nb.cells[section['start_idx']:section['end_idx']]
        new_nb.cells = section_cells
        
        # Write notebook file
        output_path = os.path.join(output_dir, section['filename'])
        with open(output_path, 'w', encoding='utf-8') as f:
            nbformat.write(new_nb, f)
        
        file_info = {
            'tag': section['tag'],
            'title': section['title'], 
            'filename': section['filename'],
            'path': output_path
        }
        
        created_files.append(file_info)
        
        # Check if this is a new file
        if section['filename'] not in existing_files:
            new_files.append(file_info)
        
        print(f"📓 {section['filename']} - {section['title']} ({len(section_cells)} cells)")
    
    # Summary
    print(f"\n✅ Created/Updated {len(created_files)} notebook files in '{output_dir}/' directory")
    
    if new_files:
        print(f"\n🆕 NEW files that weren't there before ({len(new_files)}):")
        for file_info in new_files:
            print(f"   ⭐ {file_info['filename']} - {file_info['title']}")
        print(f"\n📝 You'll need to add these {len(new_files)} new files to your _toc.yml")
    else:
        print("\n📄 No new files - all notebooks already existed (just updated content)")
    
    return created_files, new_files

# Main execution
if __name__ == "__main__":
    n_shortened = shorten_local_paths("tutorial.ipynb")
    print(f"🧹 Shortened local paths in {n_shortened} output(s) of tutorial.ipynb\n")

    print("🔄 Splitting tutorial.ipynb by tags...\n")

    created_files, new_files = split_notebook_by_tags("tutorial.ipynb", "notebooks")
    
    print(f"\n🎉 Done! Build the book with './build_docs.sh' (it runs this script and a clean build)")
    print("📝 To update in the future, just modify tutorial.ipynb and re-run this script!")