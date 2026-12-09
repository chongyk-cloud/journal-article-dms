"""Rank and retrieve indexed documents across multiple entity matches."""
import pandas as pd
import json
from modules.database import get_connection

ENTITY_NAMES = {
    'JOURNAL':'Academic Journal','RESEARCH_FIELD':'Research Field','ORG':'Organisation',
    'GPE':'Country or City','PERSON':'Person','DATE':'Date','LOC':'Location',
    'NORP':'Nationality or Group','FAC':'Facility','EVENT':'Event','WORK_OF_ART':'Publication or Work',
    'PRODUCT':'Product','LANGUAGE':'Language','LAW':'Law','TIME':'Time','MONEY':'Monetary Value',
    'PERCENT':'Percentage','QUANTITY':'Quantity','ORDINAL':'Ordinal Number','CARDINAL':'Number'
}


def build_search_conditions(query, entity_type=None, document_type=None):
    conditions = ['e.entity_text = ? COLLATE NOCASE']
    params = [query.strip()]
    if entity_type:
        conditions.append('e.entity_type = ?'); params.append(entity_type)
    if document_type:
        conditions.append('d.document_type = ?'); params.append(document_type)
    return ' AND '.join(conditions), params


def count_matching_documents(query, entity_type=None, document_type=None):
    where, params = build_search_conditions(query,entity_type,document_type)
    with get_connection() as conn:
        return conn.execute(f'''SELECT COUNT(DISTINCT d.document_id)
            FROM documents d JOIN entities e ON d.document_id=e.document_id WHERE {where}''',params).fetchone()[0]


def search_documents(query, entity_type=None, document_type=None, limit=10, offset=0):
    if not query.strip():
        return pd.DataFrame()
    where, params = build_search_conditions(query,entity_type,document_type)
    with get_connection() as conn:
        return pd.read_sql_query(f'''SELECT d.document_id AS Document_ID,d.title AS Title,
            d.document_type AS "Document Type",d.publisher AS Publisher,d.country AS Country,
            COUNT(e.entity_id) AS Matches,GROUP_CONCAT(DISTINCT e.entity_type) AS "Entity Types"
            FROM documents d JOIN entities e ON d.document_id=e.document_id WHERE {where}
            GROUP BY d.document_id,d.title,d.document_type,d.publisher,d.country
            ORDER BY Matches DESC,d.title COLLATE NOCASE,d.document_id LIMIT ? OFFSET ?''',conn,params=params+[limit,offset])


def get_matching_entities(document_id,query,entity_type=None):
    sql = '''SELECT entity_text AS Entity,entity_type AS Type,start_char AS Start,end_char AS End
        FROM entities WHERE document_id=? AND entity_text=? COLLATE NOCASE'''
    params=[document_id,query.strip()]
    if entity_type:
        sql+=' AND entity_type=?'; params.append(entity_type)
    with get_connection() as conn:
        return pd.read_sql_query(sql+' ORDER BY start_char',conn,params=params)


def get_search_entity_types():
    with get_connection() as conn:
        return [r[0] for r in conn.execute('SELECT DISTINCT entity_type FROM entities ORDER BY entity_type')]


def _matches_cte(matches):
    # Search plans are small. Bound SQL values preserve the exact indexed entity label.
    params=[]
    values=[]
    for m in matches:
        values.append('(?,?,?,?,?)')
        params.extend([m['Entity'],m['Type'],float(m['Score']),int(m['Exact']),m['Method']])
    return 'WITH terms(name,kind,weight,is_exact,reason) AS (VALUES '+','.join(values)+')',params


def _document_filters(document_type=None, country=None, eligible_ids=None):
    conditions, params = [], []
    if document_type:
        conditions.append('d.document_type = ?'); params.append(document_type)
    if country:
        # Journal country is publication metadata; article country is a named mention.
        conditions.append("""((d.document_type='Journal' AND d.country = ? COLLATE NOCASE)
            OR (d.document_type='Article' AND EXISTS (SELECT 1 FROM entities loc
              WHERE loc.document_id=d.document_id AND loc.entity_type='GPE'
                AND loc.entity_text = ? COLLATE NOCASE)))""")
        params.extend([country,country])
    if eligible_ids is not None:
        # JSON array is a single bound SQL parameter; avoids thousands of placeholders.
        conditions.append("d.document_type='Journal' AND d.document_id IN (SELECT value FROM json_each(?))")
        params.append(json.dumps(eligible_ids))
    return ('WHERE ' + ' AND '.join(conditions) if conditions else ''), params


def _ranked_cte(matches, document_type=None, country=None, eligible_ids=None):
    scope, filter_params = _document_filters(document_type,country,eligible_ids)
    cte,params=_matches_cte(matches)
    params.extend(filter_params)
    cte+=f''' , hits AS (
        SELECT e.document_id,t.name,t.kind,MAX(t.weight) AS weight,MAX(t.is_exact) AS is_exact,
            COUNT(DISTINCT e.entity_id) AS occurrences
        FROM terms t JOIN entities e ON e.entity_text=t.name COLLATE NOCASE AND e.entity_type=t.kind
        JOIN documents d ON d.document_id=e.document_id {scope}
        GROUP BY e.document_id,t.name COLLATE NOCASE,t.kind
    ), ranked AS (
        SELECT document_id,MAX(is_exact) AS exact_hit,MAX(weight) AS best_weight,
            COUNT(*) AS distinct_hits,SUM(occurrences) AS occurrences,
            GROUP_CONCAT(name, ' | ') AS matched_entities,
            MAX(weight) + 0.015*MIN(COUNT(*)-1,4) AS rank_score
        FROM hits GROUP BY document_id
    )'''
    return cte,params


def count_ranked_documents(matches, document_type=None, *, country=None, eligible_ids=None, filter_only=False):
    if not matches:
        if not filter_only:
            return 0,0
        where,params=_document_filters(document_type,country,eligible_ids)
        with get_connection() as conn:
            total=conn.execute(f'SELECT COUNT(*) FROM documents d {where}',params).fetchone()[0]
        return int(total),0
    cte,params=_ranked_cte(matches,document_type,country,eligible_ids)
    with get_connection() as conn:
        total,exact=conn.execute(cte+' SELECT COUNT(*), COALESCE(SUM(exact_hit),0) FROM ranked',params).fetchone()
    return int(total),int(exact)


def search_ranked_documents(matches, document_type=None, limit=10, offset=0, *, country=None, eligible_ids=None, filter_only=False):
    if not matches:
        if not filter_only:
            return pd.DataFrame()
        where,params=_document_filters(document_type,country,eligible_ids)
        with get_connection() as conn:
            return pd.read_sql_query(f'''SELECT d.document_id AS Document_ID,d.title AS Title,
                d.document_type AS "Document Type",d.publisher AS Publisher,d.country AS Country,
                '' AS "Matched entities",0 AS "Exact",0 AS "Distinct matches",
                0 AS "Occurrences",0.0 AS "Rank score" FROM documents d {where}
                ORDER BY d.title COLLATE NOCASE,d.document_id LIMIT ? OFFSET ?''',conn,params=params+[int(limit),int(offset)])
    cte,params=_ranked_cte(matches,document_type,country,eligible_ids)
    with get_connection() as conn:
        return pd.read_sql_query(cte+''' SELECT d.document_id AS Document_ID,d.title AS Title,
            d.document_type AS "Document Type",d.publisher AS Publisher,d.country AS Country,
            r.matched_entities AS "Matched entities",r.exact_hit AS "Exact",r.distinct_hits AS "Distinct matches",
            r.occurrences AS "Occurrences",r.rank_score AS "Rank score"
            FROM ranked r JOIN documents d ON d.document_id=r.document_id
            ORDER BY r.exact_hit DESC,r.rank_score DESC,r.distinct_hits DESC,
                d.title COLLATE NOCASE,d.document_id LIMIT ? OFFSET ?''',conn,params=params+[int(limit),int(offset)])


def get_ranked_matching_entities(document_id,matches):
    columns=['Entity','Type','Start','End','Reason','Exact','Score']
    if not matches:
        return pd.DataFrame(columns=columns)
    cte,params=_matches_cte(matches)
    with get_connection() as conn:
        return pd.read_sql_query(cte+''' SELECT e.entity_text AS Entity,e.entity_type AS Type,
            e.start_char AS Start,e.end_char AS End,t.reason AS Reason,t.is_exact AS Exact,t.weight AS Score
            FROM terms t JOIN entities e ON e.entity_text=t.name COLLATE NOCASE AND e.entity_type=t.kind
            WHERE e.document_id=? ORDER BY e.start_char,e.end_char''',conn,params=params+[document_id])
