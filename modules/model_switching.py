"""Interactive model selection. Never writes document or entity tables."""
import numpy as np
import pandas as pd
from modules.ner import extract_entity_records
from modules.similarity import (build_search_plan, get_candidate_entities, encode_entities, encode_query)
from modules.search import _document_filters
from modules.database import get_connection

NER_MODELS = ['Hybrid Academic NER', 'spaCy Small', 'spaCy Medium']
SEARCH_METHODS = ['Hybrid Intelligent Search', 'Exact Entity Matching', 'TF-IDF Search', 'MiniLM Semantic Search']
RESULT_COLS = ['Document_ID','Title','Document Type','Publisher','Country','Matched entities','Exact','Rank score']
ENTITY_COLS = ['Entity','Type','Start','End','Reason']


def article_annotations(article, nlp, model):
    """Independent annotations for the viewer, using the actual baseline pipelines."""
    if model == 'spaCy Medium':
        from modules.evaluation import load_second_model
        nlp = load_second_model('en_core_web_md')
    elif model != 'spaCy Small':
        raise ValueError('Select a supported baseline NER model.')
    doc = nlp(article['content'])
    return pd.DataFrame(extract_entity_records(doc, article['document_id']),
                        columns=['Document_ID','Entity','Type','Description','Start','End'])


def exact_results(query, entity_type=None, document_type=None, country=None, eligible_ids=None):
    scope, params = _document_filters(document_type, country, eligible_ids)
    conditions = ['e.entity_text = ? COLLATE NOCASE']
    values = [query.strip()]
    if entity_type:
        conditions.append('e.entity_type = ?'); values.append(entity_type)
    if scope:
        conditions.append(scope.removeprefix('WHERE ')); values.extend(params)
    with get_connection() as conn:
        return pd.read_sql_query('''SELECT d.document_id AS Document_ID,d.title AS Title,
            d.document_type AS "Document Type",d.publisher AS Publisher,d.country AS Country,
            GROUP_CONCAT(DISTINCT e.entity_text) AS "Matched entities",1 AS "Exact",
            COUNT(e.entity_id) AS "Rank score"
            FROM documents d JOIN entities e ON e.document_id=d.document_id WHERE '''+
            ' AND '.join(conditions)+''' GROUP BY d.document_id,d.title,d.document_type,d.publisher,d.country
            ORDER BY "Rank score" DESC,d.title COLLATE NOCASE,d.document_id''',conn,params=values)


def _analyzer():
    from sklearn.feature_extraction.text import TfidfVectorizer
    return TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True).build_analyzer()


def tfidf_results(query, entity_type, document_type, country, eligible_ids, df, raw_df):
    """Document-level TF-IDF on entity labels. Journal metadata uses the benchmark representation.
    Fit on the chosen document scope before applying country and quartile restrictions.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from modules.evaluation import corpus_fields
    scope, params = _document_filters(document_type)
    strict_scope, strict_params = _document_filters(document_type,country,eligible_ids)
    with get_connection() as conn:
        documents = conn.execute('SELECT d.document_id,d.title,d.document_type,d.publisher,d.country FROM documents d '+scope,params).fetchall()
        eligible = {r[0] for r in conn.execute('SELECT d.document_id FROM documents d '+strict_scope,strict_params)}
        rows = conn.execute('''SELECT e.document_id,e.entity_text,e.entity_type FROM entities e
            JOIN documents d ON d.document_id=e.document_id '''+scope,params).fetchall()
    if not documents or not eligible:
        return pd.DataFrame(columns=RESULT_COLS)
    by_id = {r[0]:set() for r in documents}
    for did, name, kind in rows:
        if not entity_type or kind == entity_type:
            by_id[did].add(name)
    # Exactly the same category-level representation as the journal benchmark.
    if document_type != 'Article':
        for did, fields in corpus_fields(df,raw_df).items():
            if did in by_id:
                if entity_type in fields:
                    by_id[did] = fields[entity_type]
                elif not entity_type:
                    by_id[did].update(x for values in fields.values() for x in values)
    documents = sorted(documents,key=lambda row:row[0])
    texts = [' '.join(sorted(by_id[row[0]])) for row in documents]
    vectorizer = TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True)
    try:
        matrix = vectorizer.fit_transform(texts)
    except ValueError as exc:
        if 'empty vocabulary' in str(exc): return pd.DataFrame(columns=RESULT_COLS)
        raise
    scores = (matrix @ vectorizer.transform([query]).T).toarray().ravel()
    analyzer = vectorizer.build_analyzer(); query_terms = set(analyzer(query))
    order = sorted((i for i in np.flatnonzero(scores>0) if documents[i][0] in eligible),
                   key=lambda i:(-scores[i],str(documents[i][1]).casefold(),documents[i][0]))
    output=[]
    for i in order:
        did,title,kind,publisher,country_value = documents[i]
        labels=sorted(name for name in by_id[did] if query_terms.intersection(analyzer(name)))
        output.append([did,title,kind,publisher,country_value,' | '.join(labels),0,float(scores[i])])
    return pd.DataFrame(output,columns=RESULT_COLS)


def selected_search(method, query, entity_type, document_type, country, eligible_ids, df, raw_df):
    """Return a compatible search plan, optionally with a directly ranked result frame."""
    plan={'query':query,'expanded_query':query,'matches':[],'semantic_error':False}
    if not query:
        return plan,None
    if method == 'Hybrid Intelligent Search':
        return build_search_plan(query,entity_type,document_type,top_k=8),None
    if method == 'Exact Entity Matching':
        return plan,exact_results(query,entity_type,document_type,country,eligible_ids)
    if method == 'TF-IDF Search':
        return plan,tfidf_results(query,entity_type,document_type,country,eligible_ids,df,raw_df)
    if method != 'MiniLM Semantic Search':
        raise ValueError('Unknown search method.')
    pool=get_candidate_entities(entity_type,document_type)
    if pool:
        # Same raw-query cosine ranking, threshold and expansion count as evaluation.
        scores=encode_entities(tuple(n for n,_ in pool)) @ encode_query(query)
        plan['matches']=[{'Entity':pool[i][0],'Type':pool[i][1],'Score':float(scores[i]),
                          'Exact':False,'Method':'MiniLM cosine'}
                         for i in np.argsort(-scores,kind='stable')[:8] if scores[i]>=.45]
    return plan,None


def direct_matching_entities(document_id, query, entity_type, method):
    """Explain direct retrieval with real stored spans, never invented annotations."""
    from modules.database import get_document_entities
    frame=get_document_entities(document_id).copy()
    if frame.empty: return pd.DataFrame(columns=ENTITY_COLS)
    if entity_type: frame=frame[frame['Type']==entity_type]
    if method=='Exact Entity Matching':
        # SQL NOCASE uses ASCII case-insensitivity.
        ascii_lower=lambda value:str(value).translate(str.maketrans('ABCDEFGHIJKLMNOPQRSTUVWXYZ','abcdefghijklmnopqrstuvwxyz'))
        frame=frame[frame['Entity'].map(ascii_lower)==ascii_lower(query.strip())].copy()
        frame['Reason']='Exact entity'
    elif method=='TF-IDF Search':
        analyzer=_analyzer(); terms=set(analyzer(query))
        frame=frame[frame['Entity'].map(lambda value:bool(terms.intersection(analyzer(str(value)))))].copy()
        frame['Reason']='Shared TF-IDF terms'
    else:
        raise ValueError('Not a direct retrieval method.')
    return frame
