"""GloVe vectors and part-of-speech tags, in the format of the HumanML3D evaluator."""
import pickle
from os.path import join as pjoin

import numpy as np

POS_TAGS = ('VERB', 'NOUN', 'DET', 'ADP', 'NUM', 'AUX', 'PRON', 'ADJ', 'ADV',
            'Loc_VIP', 'Body_VIP', 'Obj_VIP', 'Act_VIP', 'Desc_VIP', 'OTHER')

# Words that matter for motion get a tag of their own.
VIP_WORDS = {
    'Loc_VIP': ('left', 'right', 'clockwise', 'counterclockwise', 'anticlockwise', 'forward', 'back',
                'backward', 'up', 'down', 'straight', 'curve'),
    'Body_VIP': ('arm', 'chin', 'foot', 'feet', 'face', 'hand', 'mouth', 'leg', 'waist', 'eye', 'knee',
                 'shoulder', 'thigh'),
    'Obj_VIP': ('stair', 'dumbbell', 'chair', 'window', 'floor', 'car', 'ball', 'handrail', 'baseball',
                'basketball'),
    'Act_VIP': ('walk', 'run', 'swing', 'pick', 'bring', 'kick', 'put', 'squat', 'throw', 'hop', 'dance',
                'jump', 'turn', 'stumble', 'dance', 'stop', 'sit', 'lift', 'lower', 'raise', 'wash',
                'stand', 'kneel', 'stroll', 'rub', 'bend', 'balance', 'flap', 'jog', 'shuffle', 'lean',
                'rotate', 'spin', 'spread', 'climb'),
    'Desc_VIP': ('slowly', 'carefully', 'fast', 'careful', 'slow', 'quickly', 'happy', 'angry', 'sad',
                 'happily', 'angrily', 'sadly'),
}
VIP_TAG = {word: tag for tag, words in VIP_WORDS.items() for word in words}


class WordVectorizer:
    def __init__(self, root, prefix):
        self.vectors = np.load(pjoin(root, f'{prefix}_data.npy'))
        with open(pjoin(root, f'{prefix}_idx.pkl'), 'rb') as f:
            self.word2idx = pickle.load(f)

    def __getitem__(self, token):
        """token is "word/TAG". Returns its vector and a one-hot tag."""
        word, tag = token.split('/')
        if word in self.word2idx:
            tag = VIP_TAG.get(word, tag)
        else:
            word, tag = 'unk', 'OTHER'
        one_hot = np.zeros(len(POS_TAGS))
        one_hot[POS_TAGS.index(tag if tag in POS_TAGS else 'OTHER')] = 1
        return self.vectors[self.word2idx[word]], one_hot
