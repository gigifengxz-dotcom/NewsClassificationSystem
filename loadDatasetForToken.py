from os.path import join
import os
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

Base_dir = '.\dataset'
Text_dir = join(Base_dir, '20_newsgroups')


def get_token():
    # load the data
    texts, labels, labels_index = [], {}, []

    for name in sorted(os.listdir(Text_dir)):
        #  every file_folder under the root_file_folder should be labels with a unique number
        labels[name] = len(labels)
        path = join(Text_dir, name)
        for fname in sorted(os.listdir(path)):
            if fname.isdigit():
                fpath = join(path, fname)
                labels_index.append(labels[name])
                # skip header
                f = open(fpath, encoding='latin-1')
                t = f.read()
                i = t.find('\n\n')
                if i > 0:
                    t = t[i:]
                texts.append(t)
                f.close()
    tokenizer = Tokenizer()
    tokenizer.fit_on_texts(texts)

    return tokenizer, texts, labels, labels_index


def convert_token(news, tokenizer):
    tokenizer.fit_on_texts(news)
    sequences2 = tokenizer.texts_to_sequences(news)
    process_news = pad_sequences(sequences2, maxlen=50)
    return process_news
