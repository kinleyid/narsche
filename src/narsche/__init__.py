import numpy as np
from collections import Counter
import networkx as nx
import sys
import gzip
from tqdm import tqdm
import os, pathlib, lzma
from joblib import Parallel, delayed, effective_n_jobs
import json

from pdb import set_trace

epsilon = sys.float_info.epsilon

def get_pairs(iterable):
    """
    Gets adjacent pairs of items from some iterable collection.

    Parameters
    ----------
    iterable : list, tuple, or other iterable
        Come iterable collection such as a list or tuple.

    Returns
    -------
    pairs : list
        Adjacent pairs or items in a list.
    """

    pairs = [(a, b) for i, a in enumerate(iterable) for b in iterable[(i + 1) :]]
    return pairs


def identify_topic(words, return_scores=False):
    """
    Identify topic using tf-idf

    Parameters
    ----------
    words : list
        A list of words in a narrative. Note that because term frequency is used to evaluate topic candidacy, this should not be a list of only the unique words in a narrative---it a word occurs multiple times in the narrative, it should occur multiple times in this list.
    return_scores: bool, optional
        Whether to return the TF-IDF scores for each word in a dictionary in addition to the topic. The default is False.

    Returns
    -------
    topic : str
        The topic word.
    scores : dict
        TF-IDF scores for each word.
    """
    from wordfreq import word_frequency

    bag = set(words)  # unique words
    # get term frequency
    tf = Counter(words)
    # compute doc frequency (could be 0, in which case sub in epsilon)
    df = {word: word_frequency(word=word, lang="en", minimum=epsilon) for word in bag}
    idf = {word: np.log(1 / df[word]) for word in bag}
    tf_idf = {word: tf[word] * idf[word] for word in bag}
    # sort ascendingly
    tf_idf = {k: v for k, v in sorted(tf_idf.items(), key=lambda item: -item[1])}
    # topic is first item
    topic = next(iter(tf_idf))
    assert tf_idf[topic] == max(
        tf_idf.values()
    )  # probably not necessary but peace of mind
    if return_scores:
        out = (topic, tf_idf)
    else:
        out = topic
    return out

def _read_txt_file(filepath, encoding='utf-8', gz=False, streaming=False, skip_lines=0):
    if gz:
        open_fn = gzip.open
    else:
        open_fn = open
    if streaming:
        def _gen():
            with open_fn(filepath, 'rt', encoding=encoding) as f:
                for _ in range(skip_lines):
                    next(f, None)
                for line in f:
                    yield line.rstrip('\n')
        return _gen()
    else:
        with open_fn(filepath, 'rt', encoding=encoding) as f:
            lines = f.read().splitlines()
        return lines[skip_lines:]

def read_vectors(file, encoding="utf-8", normalize=True, streaming=False):
    """
    Create vector model from text file containing word vectors.

    Parameters
    ----------
    file : pathlike
        Path to text file containing word vectors.
    encoding : str, optional
        The encoding to use when reading the text file. The default is "utf-8".
    normalize : bool, optional
        Specifies whether to normalize the vectors for cosine similarity computation. Can be skipped for speed if vectors are already normalized. The default is True.
    streaming : bool, optional
        Specifies whether to process each line of the file as it's read (streaming=True) or to read all lines first and then process them (streaming=False). The defualt is False.

    Returns
    -------
    model : VectorModel
        A vector model based on the embeddings in the text file.
    """

    words = []
    vectors = []
    for line in tqdm(_read_txt_file(file, streaming=streaming), desc='Parsing lines'):
        # Parse vector
        word, vector = _parse_vector_line(line)
        # Accumulate
        words.append(word)
        vectors.append(vector)
    vectors = np.array(vectors)
    if normalize:
        # Normalize vector for fast dot product-based cosine similarity computation
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        vectors /= norms
    return words, vectors

def _parse_vector_line(line):
    # First item in space-delimited line is token, remaining items are vector elements
    split_line = line.rstrip("\n").split(" ")
    word = split_line[0]
    vector = np.asarray(split_line[1:]).astype(np.float32)
    return word, vector

def read_conceptnet(path, streaming=False):
    """
    Read raw ConceptNet assertions, either from .csv or .gz format. They can be downloaded from https://s3.amazonaws.com/conceptnet/downloads/2019/edges/conceptnet-assertions-5.7.0.csv.gz.

    Parameters
    ----------
    path : path-like
        Path to assertions.
    streaming : bool, optional
        Specifies whether to process each line of the file as it's read (streaming=True) or to read all lines first and then process them (streaming=False). The defualt is False.

    Returns
    -------
    networkx.Graph
        Assertions as a graph with concepts as nodes and edges as relationships. Edges have a 'weight' attribute specifying the strength of connection between concepts.
    """
    
    # https://s3.amazonaws.com/conceptnet/downloads/2019/edges/conceptnet-assertions-5.7.0.csv.gz
    path = pathlib.Path(path)
    file, ext = os.path.splitext(path)
    if ext == '.gz':
        gz = True
    elif ext == '.csv':
        gz = False
    else:
        raise ValueError('Extension is "%s", which is neither .gz nor .csv. Unsure how to read this file.' % ext)
    G = nx.Graph()
    # loop over lines
    for line in tqdm(_read_txt_file(path, gz=gz, streaming=streaming), desc='Parsing lines'):
        # Parse relation
        out = _parse_conceptnet_line(line)
        if out is None:
            continue
        else:
            words, weight = out
            # store in graph (sum weights across relation types)
            _update_edge(G, words, weight, mode='sum')
    return G

def _update_edge(graph, nodes, weight, mode, weight_name='weight'):
    prev_weight = graph.get_edge_data(*nodes, default={weight_name: 0})[weight_name]
    if mode == 'sum':
        new_weight = weight + prev_weight
    elif mode == 'max':
        new_weight = max(prev_weight, weight)
    graph.add_edge(*nodes, weight=new_weight)

def _parse_conceptnet_line(line):
    # split by tab
    cols = line.split('\t')
    # get relation
    relation = cols[1].split('/')[-1]
    # ExternalURL is a pseudo-relation; therefore skip
    if relation == 'ExternalURL':
        return None
    # columns 2 and 3 are URIs
    segmented_uris = [uri.split('/') for uri in cols[2:4]]
    # get languages
    langs = [segs[2] for segs in segmented_uris]
    # Enforce language
    if not all(lang == 'en' for lang in langs):
        return None
    # get node types
    node_types = [segs[1] for segs in segmented_uris]
    # both must be concepts
    if not all(node_type == 'c' for node_type in node_types):
        return None
    # get words
    words = [segs[3] for segs in segmented_uris]
    # only examine single words (no underscore)
    if not all(('_' not in word) for word in words):
        return None
    # get weight by parsing json from final column
    weight = json.loads(cols[-1])['weight']
    return words, weight

def read_swow(path):
    """
    Read Small World of Words (De Deyne et al., 2019; https://doi.org/10.3758/s13428-018-1115-7) association data to networkx graph. Association data can be downloaded from https://smallworldofwords.org/en/project/research.

    Parameters
    ----------
    path : path-like
        Path to a copy of strength.SWOW-EN.R1.20180827.csv.

    Returns
    -------
    networkx.Graph
        Associations as a graph, with words as nodes and relationships as edges with a "weight" attribute quantifying the associative strength.

    """
    
    with open(path, 'rt', encoding='utf-8') as f:
        lines = f.read().splitlines()
    header = lines[0].split('\t')
    is_swow = header[0] == 'cue' and header[1] == 'response' and header[4] == 'R1.Strength'
    if not is_swow:
        raise ValueError('File does not match the expected format. Make sure to use the file "strength.SWOW-EN.R1.20180827.csv" from https://smallworldofwords.org/en/project/research')
    G = nx.Graph()
    for line in tqdm(lines[1:], desc='Parsing lines'):
        # Parse line
        words, weight = _parse_swow_line(line)
        # Update edge (retain max weight)
        _update_edge(G, words, weight, mode='max')
    return G

def _parse_swow_line(line):
    elems = line.split('\t')
    words = elems[:2]
    weight = float(elems[4])
    return words, weight

class Model:
    def save(self, path):
        import pickle
        path = pathlib.Path(path)
        file, ext = os.path.splitext(path)
        if ext == '':
            path = path.with_suffix('.xz')
            basename = os.path.basename(path)
            print('Saving to %s' % basename)
        with lzma.open(path, "wb") as f:
            pickle.dump(self, f)
        """
        with open(path, "wb") as f:
            pickle.dump(self, f)
        """

    @classmethod
    def load(cls, path):
        import pickle
        path = pathlib.Path(path)
        file, ext = os.path.splitext(path)
        if ext == '':
            path = path.with_suffix('.xz')
            basename = os.path.basename(path)
            print('Loading %s' % basename)
        with lzma.open(path, 'rb') as f:
            obj = pickle.load(f)
        """
        with open(path, "rb") as f:
            obj = pickle.load(f)
        """
        if not isinstance(obj, cls):
            raise TypeError(
                "Expected instance of %s, got %s" % (cls.__name__, type(obj).__name__)
            )
        return obj

    def keep_known(self, words):
        return [word for word in words if word in self]


class VectorModel(Model):
    """
    Vector-based model

    Attributes
    ----------
    words : dict
        Dictionary mapping words in model to indices of word vectors in the matrix of word vectors (see below).
    vectors : np.ndarray
        Matrix whose rows are the word vectors.

    Methods
    -------
    compute_sim(word1, word2)
        Compute cosine similarity between word pairs.
    get_lexicon(topic, top_n=10000, including_topic=True)
        Get a lexicon of the words most related to a given topic.
    as_graph(threshold, words=None)
        Construct a NetworkModel with thresholded connections based on cosine similarity
    """

    def __init__(self, words, vectors):
        """
        Parameters
        ----------
        words : list of strings
            A list of words corresponding to the word embeddings in "vectors".
        vectors : np.ndarray
            A matrix whose rows are the word embeddings.
        """

        if isinstance(words, list):
            if not all(isinstance(word, str) for word in words):
                raise ValueError("words is not a list of strings")
        if not isinstance(vectors, np.ndarray):
            raise ValueError("vectors is not an np.ndarray")
        if len(words) != len(vectors):
            raise ValueError("different numbers of words and vectors")
        # Store as dict of words and matrix of vectors
        self.words = {w: i for i, w in enumerate(words)}
        self.vectors = vectors

    def __getitem__(self, key):
        if isinstance(key, str):
            idx = self.words[key]
            return self.vectors[idx]
        if isinstance(key, (list, set, tuple)):
            idx = [self.words[w] for w in key]
            return self.vectors[idx]
        else:
            raise ValueError("key must be a string or iterable of strings")

    def __contains__(self, word):
        return word in self.words

    def compute_sim(self, word1, word2):
        """
        Compute cosine similarity between words

        Parameters
        ----------
        word1 : str
            First word.
        word2 : str
            Second word.

        Returns
        -------
        sim : float
            Cosine similarity (nan if either word is not in the model).
        """
        # Compute similarity
        if word1 in self.words and word2 in self.words:
            sim = np.dot(self[word1], self[word2])
        else:
            sim = float("nan")
        return sim

    def get_lexicon(self, topic, top_n=10000, including_topic=True):
        """
        Get "lexicon" of words most cosine-similar to a topic word

        Parameters
        ----------
        topic : str
            Topic word.
        top_n : int, optional
            Size of lexicon to extract. Default is 10,000
        including_topic : bool, optional
            Specifies whether the topic word should be included in the lexicon. Default is True.

        Returns
        -------
        lexicon : list of strings
            List of words most related to the topic word.
        """

        # First compute similarities (faster than constructing new matrix not including topic)
        similarities = np.matmul(self.vectors, self[topic])
        if not including_topic:
            # Topic word is guaranteed to be most similar to itself
            top_n = top_n + 1
        if top_n > len(self.words):
            raise ValueError('top_n (%s) exceeds the number of words in the model (%s).' % (top_n, len(self.words)))
        # Split at top_n
        lex_idx = np.argpartition(similarities, -top_n)[-top_n:]
        # Need to map from index to words---only create this inverse mapping once as needed
        if "_rev_idx" not in dir(self):
            self._rev_idx = {i: w for w, i in self.words.items()}
        lexicon = [self._rev_idx[i] for i in lex_idx]
        # Remove topic word itself?
        if not including_topic:
            lexicon.pop(lexicon.index(topic))
        return lexicon

    def as_graph(self, threshold, words=None):
        """
        Convert vector model to network model.

        Parameters
        ----------
        threshold : float
            Only pairs of words whose cosine similarity is greater than or equal to this threshold will share an edge in the resulting network.
        words : list of strings, optional
            For speed, only this subset of words will be used to produce the network (rather than all words in the vector-based model).

        Returns
        -------
        model : NetworkModel
            Graph-based model.
        """

        # Get only those tokens that are actually in current dictionary
        if words == None:
            words = list(self.words.keys())
        pairs = get_pairs(words)
        graph = nx.Graph()
        for word1, word2 in tqdm(pairs, desc='Computing sim.'):
            sim = self.compute_sim(word1, word2)
            if sim >= threshold:
                graph.add_edge(word1, word2, weight=sim)
        # Create network model
        return NetworkModel(graph)


class NetworkModel(Model):
    """
    Network-based model

    Attributes
    ----------
    graph : networkx.Graph
        Graph of words and their weighted connections

    Methods
    -------
    compute_sim(word1, word2)
        Compute similarity by length of shortest path between words.
    get_lexicon(topic, max_steps=2, including_topic=True)
        Get "lexicon" of words most related to a topic word (its ego graph).
    largest_component(words)
        Get largest component on the subgraph induced by a set of words.
    """

    def __init__(self, graph, compute_inverse_weight=True):
        """
        Parameters
        ----------
        graph : networkx.Graph
            Network of words whose edges include a "weight" attribute.
        compute_inverse_weight : bool, optional
            Specifies whether to compute an additional "inverse_weight" attribute, which is used to find the shortest path length between words. Default is True.
        """
        if not isinstance(graph, nx.Graph):
            raise TypeError("Expected a networkx.Graph, got %s" % type(graph).__name__)

        if compute_inverse_weight:
            # Compute inverse weight
            inv_weight = {}
            for a, b, data in tqdm(graph.edges(data=True), desc='Inverting weights'):
                inv_weight[(a, b)] = 1 / data["weight"]
            nx.set_edge_attributes(graph, inv_weight, "inv_weight")

        self.graph = graph

    def __contains__(self, word):
        return word in self.graph

    def compute_sim(self, word1, word2):
        """
        Compute efficiency-based similarity (i.e., the length of the shortest path between words).

        Parameters
        ----------
        word1 : str
            First word.
        word2 : str
            Second word

        Returns
        -------
        efficiency : float
            Efficiency-based similarity measure (0 if no path exists between words; nan if either word is not in the graph).
        """
        # Compute similarity by local efficiency metric

        if word1 in self.graph and word2 in self.graph:
            try:
                distance, path = nx.bidirectional_dijkstra(
                    self.graph, word1, word2, weight="inv_weight"
                )
                efficiency = 1 / distance
            except:
                # No path between nodes
                efficiency = 0
        else:
            efficiency = float("nan")
        return efficiency

    def get_lexicon(self, topic, max_steps=2, including_topic=True):
        """
        Get "lexicon" of words most related to a topic. This function is a wrapper around networkx.ego_graph()

        Parameters
        ----------
        topic : str
            Topic word.
        max_steps : int, optional
            Number of steps to traverse to identify related words. Default is 2.
        including_topic : bool, optional
            Specifies where the topic word should be included in the lexicon. Default is True.

        Returns:
        lexicon : list of strings
            List of words most related to the topic.
        """
        ego_graph = nx.ego_graph(
            self.graph, n=topic, radius=max_steps, center=including_topic, distance=None
        )
        lexicon = [w for w in ego_graph]
        return lexicon

    def largest_component(self, words):
        """
        Get largest network component in the subgraph induced by words. The "component-size" schematicity measure is the cardinality of this largest component divided by the cardinality of the subgraph representing the entire narrative.

        Parameters
        ----------
        words : list of strings
            Words by which to induce subgraph.

        Returns
        -------
        component : networkx.Graph
            Largest network component.
        """
        subgraph = self.graph.subgraph(words)
        components = nx.connected_components(subgraph)
        components_by_size = list(sorted(components, key=len, reverse=True))
        if len(components_by_size) == 0:
            # No component
            largest_component = nx.Graph()
        else:
            # Get words in largest component
            largest_component = components_by_size[0]
        return largest_component


class Tokenizer:
    """
    SpaCy-based tokenizer

    Attributes
    ----------
    nlp : spacy model
        SpaCy model used to tokenize

    Methods
    -------
    tokenize(text, lowercase=True, rm_stops=True, only_content=True, lemmatize=False)
        Tokenize a piece of text.
    """

    def __init__(self, spacy_model="en_core_web_sm"):
        """
        Parameters
        ----------
        spacy_model : str, optional
            Spacy model to use for tokenization. The default is "en_core_web_sm".
        """
        import spacy
        self.nlp = spacy.load(spacy_model)

    def tokenize(
        self,
        text,
        lowercase=True,
        rm_stops=True,
        only_content=True,
        lemmatize=False,
    ):
        """
        Tokenize text (lowercase and keep only non-stop content words)

        Parameters
        ----------
        text : str
            Text to be tokenized.
        lowercase : bool, optional
            Specifies whether to convert words to lowercase. Default is True.
        rm_stops : bool, optional
            Specifies whether to remove stopwords. Default is True.
        only_content : bool, optional
            Specifies whether to keep only content words (nounds, verbs, adjectives, adverbs) as identified by SpaCy's part-of-speech tagger. Default is True.
        lemmatize : bool, optional
            Specifies whether to lemmatize tokens using SpaCy's lemmatizer. Default is False.

        Returns
        -------
        tokens : list of strings
            List of tokens
        """
        doc = self.nlp(text)
        tokenized = []
        for tok in doc:

            keep_word = True

            if rm_stops and tok.is_stop:
                keep_word = False

            if only_content and not self.is_content(tok):
                keep_word = False

            if keep_word:

                if lemmatize:
                    word = tok.lemma_
                else:
                    word = tok.text

                if lowercase:
                    word = word.lower()

                tokenized.append(word)

        return tokenized
    
    def is_content(self, token):
        """
        Check whether a token (returned by a spaCy model) is a content word.

        Parameters
        ----------
        token : spacy.tokens.token.Token
            A token (i.e. an element of a spaCy doc returned by nlp()).

        Returns
        -------
        bool
            Whether the token is a content word.
        """
        return token.pos_ in ("NOUN", "VERB", "ADJ", "ADV")


def schematicity(words, model, method, topic=None, pairs=None, lex_size=None, n_jobs=1, verbose=True):
    """
    Compute schematicity using a variety of methods

    Parameters
    ----------
    words : list of strings
        Tokens from a narrative.
    model : VectorModel or NetworkModel
        The model to use for computing schematicity.
    method : str
        The method of computing schematicity ('on-topic-ppn', 'topic-relatedness', 'pairwise-relatedness', or 'component-size').
    topic : str
        Topic word to use for topic-based methods (on-topic-ppn and topic-relatedness). Ignored for other methods. The default value is None.
    pairs : str
        For the pairwise-relatedness measure, which pairs should be used ('all' for all pairs, 'adj' for bigrams/adjacent pairs). Ignored for other methods. The default value is None.
    lex_size : int
        For on-topic-ppn, this parameter is passed to the .get_lexicon() method of the model. Ignored for other methods. The default value is None.
    n_jobs : int
        For the pairwise-relatedness measure, this argument can be used to parallelize cosine similarity computations. This is intented to accelerate pairwise efficiency calculations for network models. The default value is 1 (no parallelization).
    verbose : bool
        If True, show a progress bar (if applicable).

    Returns
    -------
    schematicity : float
        Schematicity measure computed by the requested method.
    """

    # Validation
    if type(words) is not list:
        raise ValueError("words must be a list")
    if len(words) == 0:
        raise ValueError("words is empty")
    if not all(type(word) is str for word in words):
        raise ValueError("all words must be strings")
    valid_methods = [
        "on-topic-ppn",
        "topic-relatedness",
        "pairwise-relatedness",
        "component-size",
    ]
    if method not in valid_methods:
        raise ValueError("method must be one of %s" % valid_methods)

    if method in ["on-topic-ppn", "topic-relatedness"]:
        if topic == None:
            raise ValueError('topic must be specified for method "%s"' % method)
        elif topic not in model:
            raise ValueError('topic "%s" is not in model' % topic)
    elif method == "pairwise-relatedness":
        if pairs not in ["all", "adj", "adjacent"]:
            raise ValueError(
                'pairs must be one of "all", "adj" for method "pairwise-relatedness"'
            )
    elif method == "component-size":
        if not isinstance(model, NetworkModel):
            raise ValueError('model must be a NetworkModel for method "component-size"')

    if not all(word in model for word in words):
        raise ValueError(
            "not all words are in model. Use .keep_known() to filter out words not in the model"
        )
    if n_jobs != 1 and method != 'pairwise-relatedness':
        raise Warning('Parallel computing is only implemented for the "pairwise-relatedness" method.')
    else:
        n_jobs = effective_n_jobs(n_jobs)

    if method == "on-topic-ppn":
        if isinstance(model, VectorModel):
            kwargs = {} if lex_size == None else {"top_n": lex_size}
        elif isinstance(model, NetworkModel):
            kwargs = {} if lex_size == None else {"max_steps": lex_size}
        else:
            raise ValueError("model must be a VectorModel or NetworkModel")
        lexicon = model.get_lexicon(topic, **kwargs)
        on_topic = [t in lexicon for t in words]
        ppn_on_topic = np.mean(on_topic)
        return ppn_on_topic

    elif method == "topic-relatedness":
        sims = []
        for word in tqdm(words, desc='Computing sim.', disable=not verbose):
            sim = model.compute_sim(word, topic)
            sims.append(sim)
        return np.mean(sims)

    elif method == "pairwise-relatedness":
        # Get word pairs
        if pairs == "all":
            word_pairs = get_pairs(words)
        elif pairs in ["adj", "adjacent"]:
            word_pairs = list(zip(words[:-1], words[1:]))
        # Compute average pairwise similarity
        sims = Parallel(n_jobs=n_jobs)(
            # delayed(self._single_permutation)(*perm)
            delayed(model.compute_sim)(*word_pair)
            for word_pair in tqdm(word_pairs, desc='Computing sim.', disable=not verbose)
        )
        return np.mean(sims)

    elif method == "component-size":
        # Get largest fully-connected component
        largest_component = model.largest_component(words)
        return len(largest_component) / len(words)
