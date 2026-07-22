import os

class Dictionary:
    def __init__(self, filepath):
        self.symbols = []
        self.indices = {}
        self.special_tokens = set()
        
        # 加载字典文件
        if os.path.exists(filepath):
            with open(filepath, 'r', encoding='utf-8') as f:
                lines = f.readlines()
                for line in lines:
                    sym = line.strip()
                    self.add_symbol(sym)
        else:
            raise FileNotFoundError(f"Dictionary file not found: {filepath}")

        # 确保基础特殊符号存在 (Uni-Mol 约定)
        # padding_idx 通常是 0 (dict.txt 第一行是 [PAD])
        self.pad_word = '[PAD]'
        self.unk_word = '[UNK]'
        self.bos_word = '[CLS]' # Uni-Mol 用 CLS 作为开始
        self.eos_word = '[SEP]' # Uni-Mol 用 SEP 作为结束

        self.pad_index = self.indices.get(self.pad_word, 0)
        self.unk_index = self.indices.get(self.unk_word, self.add_symbol(self.unk_word))
        self.bos_index = self.indices.get(self.bos_word, self.add_symbol(self.bos_word))
        self.eos_index = self.indices.get(self.eos_word, self.add_symbol(self.eos_word))

    def add_symbol(self, word):
        if word not in self.indices:
            idx = len(self.symbols)
            self.symbols.append(word)
            self.indices[word] = idx
            return idx
        return self.indices[word]

    def index(self, sym):
        return self.indices.get(sym, self.unk_index)

    def __len__(self):
        return len(self.symbols)

    def pad(self):
        return self.pad_index
    
    def bos(self):
        return self.bos_index

    def eos(self):
        return self.eos_index