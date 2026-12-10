"""Conservative natural-language parser for academic search constraints.

Topics remain free text for the V3 semantic engine; explicit metadata filters
are never treated as semantic terms. No external model/API is used here.
"""
import re
import unicodedata


def normalize(text):
    return ' '.join(unicodedata.normalize('NFKC', str(text)).split())


def _interpret_query_v31(query, countries, selected_scope=None):
    original = normalize(query)
    topic = original.rstrip('?!')
    filters = {'country': None, 'quartile': None}
    warnings = []
    # Extract one unambiguous quartile; do not silently choose between Q1/Q2.
    quartiles = {m.upper() for m in re.findall(r'\bQ[1-4]\b', topic, re.I)}
    if len(quartiles) > 1:
        raise ValueError('Please specify only one journal quartile per search.')
    if quartiles:
        filters['quartile'] = next(iter(quartiles))
        topic = re.sub(r'\bQ[1-4]\b', ' ', topic, flags=re.I)
    # Country constraint is recognised only with explicit geographic syntax.
    country_map = {normalize(c).casefold(): normalize(c) for c in countries if isinstance(c, str) and c.strip()}
    for alias, target in {'UK':'United Kingdom','USA':'United States','US':'United States','U.S.':'United States','U.S.A.':'United States'}.items():
        if target.casefold() in country_map:
            country_map[alias.casefold()] = country_map[target.casefold()]
    if country_map:
        names = '|'.join(re.escape(x) for x in sorted(country_map, key=len, reverse=True))
        m = re.search(r'\b(?:(?:published|based|located|conducted)\s+in|in|from)\s+(?:the\s+)?('+names+r')\s*$', topic, flags=re.I)
        if m:
            filters['country'] = country_map[m.group(1).casefold()]
            topic = topic[:m.start()]
    topic = normalize(topic)
    # Remove optional command framing, but preserve bare named entities/titles.
    topic = re.sub(r'^(?:please\s+)?(?:find|show(?:\s+me)?|search\s+for|look\s+for)\s+', '', topic, flags=re.I)
    scope = None
    # Recognise plural scope words in a search instruction; not singular words in titles.
    m = re.search(r'\b(journals|articles|research papers)\b', topic, flags=re.I)
    if m:
        scope = 'Journal' if m.group(1).casefold() == 'journals' else 'Article'
        topic = topic[:m.start()] + ' ' + topic[m.end():]
    # Strip search framing only when a document type/filter was recognised or
    # when the phrase starts with a generic research instruction.
    if scope or filters['country'] or filters['quartile']:
        topic = re.sub(r'^\s*(?:about|on|related\s+to|mentioning|containing|for)\s+', '', topic, flags=re.I)
        topic = re.sub(r'\s+(?:about|on|related\s+to|mentioning|containing|for)\s*$', '', topic, flags=re.I)
    topic = re.sub(r'^\s*research\s+(?:about|on|into)\s+', '', topic, flags=re.I)
    topic = normalize(topic).strip(' ,;:')
    if topic.casefold() in {'all','the','a','an','research'}:
        topic = ''
    if filters['quartile']:
        if scope == 'Article' or selected_scope == 'Article':
            raise ValueError('Quartiles describe journals, not uploaded articles. Choose journals or remove the quartile.')
        scope = 'Journal'
    if selected_scope and scope and selected_scope != scope:
        raise ValueError('The document type in your query conflicts with the Search in filter. Please make them consistent.')
    scope = selected_scope or scope
    if filters['country'] and scope != 'Journal':
        warnings.append('For uploaded articles, country means a recognised country mention, not the publication country.')
    return {'original': original, 'topic': topic, 'scope': scope, 'filters': filters, 'warnings': warnings}


def eligible_journal_ids(df, quartile):
    """IDs use exactly the same cleaned dataframe as the journal index."""
    if not quartile:
        return None
    return df.loc[df['Best Quartile'].astype(str).str.strip().str.upper().eq(quartile), 'Document_ID'].astype(str).tolist()


# Natural language front-end. Keep the existing retrieval contract unchanged.
_SCOPE_WORDS = r'(?:journals|articles|research papers)'
_INTENT = re.compile(r'^(?:please\s+)?(?:can|could|would)\s+you\s+(?:please\s+)?', re.I)
_COMMAND = re.compile(r'^(?:please\s+)?(?:find|show|give|list|recommend|search\s+for|look\s+for)\s+(?:me\s+)?(?:some\s+|all\s+|the\s+)?', re.I)
_TOPIC = r'(?:about|on|related\s+to|focusing\s+on|focused\s+on|dealing\s+with|that\s+(?:discuss|cover|mention|focus\s+on)|mentioning|containing|regarding|concerning|for)'
_QUARTILE_WORDS = {'first':'Q1','second':'Q2','third':'Q3','fourth':'Q4','1st':'Q1','2nd':'Q2','3rd':'Q3','4th':'Q4'}
_COUNTRY_ALIASES = {'UK':'United Kingdom','USA':'United States','US':'United States','U.S.':'United States','U.S.A.':'United States'}


def interpret_query(query, countries, selected_scope=None):
    """Recognise common request phrasings without changing retrieval or filters.

    A single country and quartile are supported, as in the existing database
    search interface. Preserve a bare title/entity instead of rewriting it.
    """
    original = normalize(query)
    text = original.rstrip('?!')
    cleaned = _COMMAND.sub('', _INTENT.sub('', text), count=1)
    # Only expand natural-language syntax for explicit requests; an exact title
    # should continue to use the existing parser's behavior.
    has_scope = bool(re.search(r'\b'+_SCOPE_WORDS+r'\b', cleaned, re.I))
    has_command = cleaned != text
    has_quartile = bool(re.search(r'\b(?:Q\s*[1-4]|quartile\s*[1-4]|(?:first|second|third|fourth|[1-4](?:st|nd|rd|th))\s*[- ]?\s*quartile)\b', cleaned, re.I))
    if not (has_scope or has_command or has_quartile):
        return _interpret_query_v31(original, countries, selected_scope)
    text = cleaned
    text = re.sub(r'\b(first|second|third|fourth|1st|2nd|3rd|4th)\s*[- ]?\s*quartile\b', lambda m:_QUARTILE_WORDS[m[1].lower()],text,flags=re.I)
    text = re.sub(r'\bquartile\s*([1-4])\b',r'Q\1',text,flags=re.I)
    text = re.sub(r'\bQ\s*([1-4])\b',r'Q\1',text,flags=re.I)
    country_map = {normalize(c).casefold():normalize(c) for c in countries if isinstance(c,str) and c.strip()}
    for alias,target in _COUNTRY_ALIASES.items():
        if target.casefold() in country_map:
            country_map[alias.casefold()] = country_map[target.casefold()]
    country_hits=[]
    if country_map:
        names='|'.join(re.escape(x) for x in sorted(country_map,key=len,reverse=True))
        # Reject unsupported multiple-country filters rather than treating the
        # second country as a topic.
        multi = re.search(r'\b(?:in|from)\s+(?:the\s+)?('+names+r')\s*(?:,|/|\band\b|\bor\b)\s*(?:the\s+)?('+names+r')(?=\s*(?:$|[,;]|\b'+_TOPIC+r'\b|\b'+_SCOPE_WORDS+r'\b|\bQ[1-4]\b))',text,flags=re.I)
        if multi:
            raise ValueError('Please specify only one country per search.')
        # Recognise geography only at the end or before an explicit topic/scope
        # boundary. Do not remove a country embedded in a longer topic phrase.
        pattern=(r'\b(?:(?:published|based|located|conducted)\s+in|in|from)\s+(?:the\s+)?('
            +names+r')(?=\s*(?:$|[,;]|\b'+_TOPIC+r'\b|\b'+_SCOPE_WORDS+r'\b|\bQ[1-4]\b))')
        def extract(m):
            country_hits.append(country_map[m[1].casefold()]); return ' '
        text=re.sub(pattern,extract,text,flags=re.I)
    if len(set(country_hits))>1:
        raise ValueError('Please specify only one country per search.')
    # Canonicalise topic connectors only when they occur at the beginning of
    # the remaining topic after a document-type command, not inside titles.
    text=re.sub(r'(\b'+_SCOPE_WORDS+r'\b)[\s,;]+'+_TOPIC+r'\s+',r'\1 about ',text,flags=re.I)
    text=re.sub(r'^\s*'+_TOPIC+r'\s+','about ',text,flags=re.I)
    text=normalize(text).strip(' ,;:')
    if country_hits:
        text=(text+' in '+country_hits[0]).strip()
    result=_interpret_query_v31(text,countries,selected_scope)
    result['original']=original
    return result
