from .zip_zip_tree import ZipZipTreeCache
from .lru_k import LRUKCache
from .arc import ARCCache
from .wtinylfu import WTinyLFUCache
from .buffer_pool import BufferPoolManager

POLICY_MAP = {
    "zip_zip_tree":    ZipZipTreeCache,
    "lru_k":           LRUKCache,
    "arc":             ARCCache,
    "wtinylfu":        WTinyLFUCache,
}
