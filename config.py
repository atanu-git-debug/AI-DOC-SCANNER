from models import FileTypeConfig
from handlers import *

EXTENSION_MAP = {
    # text
    '.txt': FileTypeConfig(kind='text', handler=handle_text),
    '.md': FileTypeConfig(kind='text', handler=handle_text),
    '.csv': FileTypeConfig(kind='text', handler=handle_text),
    '.json': FileTypeConfig(kind='text', handler=handle_text),
    '.xml': FileTypeConfig(kind='text', handler=handle_text),
    '.yaml': FileTypeConfig(kind='text', handler=handle_text),
    '.yml': FileTypeConfig(kind='text', handler=handle_text),
    '.ini': FileTypeConfig(kind='text', handler=handle_text), 
    '.cfg': FileTypeConfig(kind='text', handler=handle_text), 
    '.log': FileTypeConfig(kind='text', handler=handle_text),
    
    # images (OCR)
    '.png': FileTypeConfig(kind='image', handler=handle_image),
    '.jpg': FileTypeConfig(kind='image', handler=handle_image),
    '.jpeg': FileTypeConfig(kind='image', handler=handle_image),
    '.bmp': FileTypeConfig(kind='image', handler=handle_image),
    '.tiff': FileTypeConfig(kind='image', handler=handle_image),
    '.webp': FileTypeConfig(kind='image', handler=handle_image),
    '.gif': FileTypeConfig(kind='image', handler=handle_image),

    # documents
    '.pdf': FileTypeConfig(kind='pdf', handler=handle_pdf),
    '.docx': FileTypeConfig(kind='doc', handler=handle_doc),
    '.doc': FileTypeConfig(kind='doc', handler=handle_doc),
    '.pptx': FileTypeConfig(kind='ppt', handler=handle_ppt),
    '.ppt': FileTypeConfig(kind='ppt', handler=handle_ppt),
    '.xlsx': FileTypeConfig(kind='excel', handler=handle_excel),
    '.xls': FileTypeConfig(kind='excel', handler=handle_excel),
    
    '.odt': FileTypeConfig(kind='doc', handler=handle_doc), 
    '.ods': FileTypeConfig(kind='excel', handler=handle_excel), 
    '.odp': FileTypeConfig(kind='image', handler=handle_image),

    # code
    '.py':FileTypeConfig(kind='code', handler=handle_code), 
    '.pyw': FileTypeConfig(kind='code', handler=handle_code),
    '.js': FileTypeConfig(kind='code', handler=handle_code), 
    '.ts': FileTypeConfig(kind='code', handler=handle_code),
    '.java': FileTypeConfig(kind='code', handler=handle_code), 
    '.kt': FileTypeConfig(kind='code', handler=handle_code),
    '.c': FileTypeConfig(kind='code', handler=handle_code), 
    '.cpp': FileTypeConfig(kind='code', handler=handle_code), 
    '.h': FileTypeConfig(kind='code', handler=handle_code), 
    '.hpp': FileTypeConfig(kind='code', handler=handle_code),
    '.cs': FileTypeConfig(kind='code', handler=handle_code),
    '.go': FileTypeConfig(kind='code', handler=handle_code),
    '.rs': FileTypeConfig(kind='code', handler=handle_code),
    '.php': FileTypeConfig(kind='code', handler=handle_code),
    '.rb': FileTypeConfig(kind='code', handler=handle_code),
    '.swift': FileTypeConfig(kind='code', handler=handle_code),
    '.scala': FileTypeConfig(kind='code', handler=handle_code),
    '.sh': FileTypeConfig(kind='code', handler=handle_code), 
    '.bash': FileTypeConfig(kind='code', handler=handle_code), 
    '.zsh': FileTypeConfig(kind='code', handler=handle_code),
    '.ps1': FileTypeConfig(kind='code', handler=handle_code),
    '.html': FileTypeConfig(kind='code', handler=handle_code), 
    '.htm': FileTypeConfig(kind='code', handler=handle_code),
    '.css': FileTypeConfig(kind='code', handler=handle_code), 
    '.scss': FileTypeConfig(kind='code', handler=handle_code),
    '.sql': FileTypeConfig(kind='code', handler=handle_code)
}
