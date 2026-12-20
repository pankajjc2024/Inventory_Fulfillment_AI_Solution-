"""
Apex Logistics - Inventory & Fulfillment Exception Engine (Streamlit app)

Converted from MLS_Inventory_Fulfillment_Exception_Engine_v2.ipynb.
The schema, verified query library, prompts and tool functions are the notebook's own.

Run locally:  streamlit run app.py
Needs next to this file: supply_chain_ops.db, test_queries.csv (Evaluation tab only)
Needs as secrets:        OPENAI_API_KEY, OPENAI_API_BASE (if your key uses a custom endpoint)
"""

import json  # Read and write JSON data
import os  # Interact with the operating system and environment variables
import re  # Perform regular expression-based text processing
import sqlite3  # Connect to and query the SQLite database
import warnings  # Manage Python warning messages
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd  # Data manipulation and analysis
import sqlparse  # Parse and format SQL queries
import streamlit as st  # Web application framework
from langchain_openai import ChatOpenAI  # Use OpenAI chat models through LangChain

warnings.filterwarnings('ignore')

# Must be the first Streamlit command in the script
st.set_page_config(
    page_title='Apex Logistics | Exception Engine',
    page_icon='📦',
    layout='wide',
)

APP_DIR = Path(__file__).resolve().parent
db_path = APP_DIR / 'supply_chain_ops.db'
test_queries_path = APP_DIR / 'test_queries.csv'
DATA_TABLES = ['warehouse_master', 'inventory_levels', 'shipment_tracker', 'carrier_performance']


# ============================================================
# CREDENTIALS, MODELS AND DATABASE CONNECTION
# ============================================================

def get_setting(name):
    '''Looks up a setting in Streamlit secrets, then environment variables, then a local config.json.'''
    try:
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass  # No secrets file exists, which is normal when running locally
    if os.environ.get(name):
        return os.environ[name]
    config_file = APP_DIR / 'config.json'
    if config_file.exists():
        return json.loads(config_file.read_text()).get(name)
    return None


@st.cache_resource
def load_models(api_key, api_base):
    '''Creates the two models: a light one for routing/generation, a stronger one for validation.'''
    options = {'api_key': api_key, 'temperature': 0}
    if api_base:
        options['base_url'] = api_base
    return ChatOpenAI(model='gpt-4o-mini', **options), ChatOpenAI(model='gpt-4o', **options)


@st.cache_resource
def connect_database(path):
    '''Opens the database read-only. Streamlit uses several threads, so the thread check is disabled.'''
    return sqlite3.connect(f'{Path(path).as_uri()}?mode=ro', uri=True, check_same_thread=False)

# ============================================================
# DATABASE SCHEMA (passed to the LLM)
# ============================================================

database_schema = """
warehouse_master:
  warehouse_id (TEXT, PK): US MSA facility code (e.g., WH_ORD_01, WH_DFW_02)
  warehouse_name (TEXT): legal facility name (e.g., 'Chicago O\'Hare Hub', 'Dallas Fort-Worth Main')
  region (TEXT): US Census Region (Northeast, Midwest, South, West)
  max_capacity_pallet_positions (INTEGER): total high-bay pallet position capacity
  current_occupancy_pct (REAL): utilization percentage; high occupancy threshold is >= 85.0
  is_cbp_bonded_ftz (INTEGER): 1 if CBP-bonded or Foreign Trade Zone, 0 otherwise

inventory_levels:
  inventory_id (INTEGER, PK): auto-increment identifier
  warehouse_id (TEXT, FK): joins to warehouse_master.warehouse_id
  sku_id (TEXT): unique stock keeping unit code
  sku_category (TEXT): one of Consumer Packaged Goods, Automotive Parts, Cold-Chain Perishables, Apparel, Industrial
  units_on_hand (INTEGER): physical stock count in warehouse
  reorder_point (INTEGER): minimum stock threshold before replenishment order
  unit_cost_usd (REAL): carrying unit cost under US GAAP (ASC 330)
  last_restock_date (DATE): date of last inventory receipt

shipment_tracker:
  shipment_id (TEXT, PK): unique BOL or tracking number (e.g., BOL-000001)
  order_id (TEXT): client purchase order reference (e.g., PO-100001)
  origin_warehouse_id (TEXT, FK): joins to warehouse_master.warehouse_id
  scac_code (TEXT, FK): joins to carrier_performance.scac_code
  promised_ship_date (DATE): contractual SLA dispatch date
  actual_ship_date (DATE): actual gate-out dispatch date, NULL if pending
  delivery_status (TEXT): one of On-Time, Delayed, In-Transit, Cancelled
  delay_reason (TEXT): one of 'FMCSA Driver HOS Limit', 'DOT Road Closure', 'Chassis Shortage', 'CBP Freight Hold', 'Warehouse Backlog', 'N/A'

carrier_performance:
  scac_code (TEXT, PK): NMFTA Standard Carrier Alpha Code (e.g., FEDX, UPSN, XPOF, JBHA, ODFL)
  carrier_name (TEXT): legal corporate name of carrier
  otif_compliance_pct (REAL): On-Time In-Full delivery percentage as a decimal (e.g., 0.94 for 94%)
  avg_delay_hours (REAL): mean delivery delay in hours
  otif_chargeback_usd (REAL): accrued SLA non-compliance penalties in USD

Business rules:
- Stockout definition: units_on_hand = 0
- Below reorder definition: units_on_hand > 0 AND units_on_hand <= reorder_point
- High occupancy threshold: current_occupancy_pct >= 85.0
- Delayed shipments: delivery_status = 'Delayed'
- In-transit shipments: delivery_status = 'In-Transit'
- Inventory value formula: units_on_hand * unit_cost_usd
"""

# ============================================================
# VERIFIED QUERY TEMPLATE LIBRARY
# ============================================================

verified_query_library = {
    'VQ1': {
        'description': 'Regional stockout count showing which US regions have the most SKUs currently at zero units on hand',
        'sql': """SELECT w.region,
     COUNT(*) AS stockout_skus
FROM inventory_levels i
JOIN warehouse_master w ON i.warehouse_id = w.warehouse_id
WHERE i.units_on_hand = 0
GROUP BY w.region
ORDER BY stockout_skus DESC"""
    },


    'VQ2': {
        'description': 'SKU categories with the most items currently below reorder point but not yet stocked out, indicating near-term replenishment need',
        'sql': """SELECT sku_category,
     COUNT(*) AS below_reorder_skus
FROM inventory_levels
WHERE units_on_hand > 0 AND units_on_hand <= reorder_point
GROUP BY sku_category
ORDER BY below_reorder_skus DESC"""
    },


    'VQ3': {
        'description': 'Warehouses at or above the 85% high-occupancy threshold, indicating capacity risk',
        'sql': """SELECT warehouse_id,
     warehouse_name,
     region,
     current_occupancy_pct
FROM warehouse_master
WHERE current_occupancy_pct >= 85.0
ORDER BY current_occupancy_pct DESC"""
    },


    'VQ4': {
        'description': 'Total count of shipments currently marked as Delayed in the shipment tracker',
        'sql': """SELECT COUNT(*) AS delayed_count
FROM shipment_tracker
WHERE delivery_status = 'Delayed'"""
    },


    'VQ5': {
        'description': 'Carriers ranked from worst to best by On-Time In-Full (OTIF) compliance percentage',
        'sql': """SELECT scac_code,
     carrier_name,
     otif_compliance_pct
FROM carrier_performance
ORDER BY otif_compliance_pct ASC"""
    },


    'VQ6': {
        'description': 'Carrier with the highest accrued OTIF chargeback penalties in USD',
        'sql': """SELECT * FROM (
    SELECT carrier_name,
         otif_chargeback_usd
    FROM carrier_performance
    ORDER BY otif_chargeback_usd DESC
    LIMIT 1)"""
    },


    'VQ7': {
    'description': 'Top 5 warehouses ranked by total inventory value (units_on_hand * unit_cost_usd), showing where carrying cost is concentrated',
    'sql': """SELECT * FROM (SELECT w.warehouse_id,
     w.warehouse_name,
     ROUND(SUM(i.units_on_hand * i.unit_cost_usd), 2) AS inventory_value_usd
FROM inventory_levels i
JOIN warehouse_master w ON i.warehouse_id = w.warehouse_id
GROUP BY w.warehouse_id
ORDER BY inventory_value_usd DESC
LIMIT 5)"""
},


    'VQ8': {
        'description': 'Most common reasons for shipment delays with occurrence counts across all delayed shipments',
        'sql': """SELECT delay_reason,
     COUNT(*) AS occurrences
FROM shipment_tracker
WHERE delivery_status = 'Delayed'
GROUP BY delay_reason
ORDER BY occurrences DESC"""
    },


    'VQ9': {
        'description': 'Average occupancy comparison between CBP-bonded/FTZ warehouses and non-bonded facilities',
        'sql': """SELECT is_cbp_bonded_ftz,
     ROUND(AVG(current_occupancy_pct), 2) AS avg_occupancy_pct,
     COUNT(*) AS warehouse_count
FROM warehouse_master
GROUP BY is_cbp_bonded_ftz"""
    },


    'VQ10': {
        'description': 'Aggregate count of shipments currently in transit broken down by carrier SCAC code',
        'sql': """SELECT scac_code,
     COUNT(*) AS in_transit_count
FROM shipment_tracker
WHERE delivery_status = 'In-Transit'
GROUP BY scac_code
ORDER BY in_transit_count DESC"""
    }
}

# ============================================================
# TOOL FUNCTIONS
# ============================================================

def classify_intent(user_question, query_library):
    '''
    Classifies the user question and decides which route to take.

    Parameters:
    - user_question (str): The natural language question from the user.
    - query_library (dict): The verified query template library.

    Returns:
    - dict: Contains 'route' (verified or generated), 'query_id' (template ID or None),
            and 'match_reason' (short explanation of the decision).
    '''

    library_descriptions = '\n'.join(
        [f"{qid}: {entry['description']}" for qid, entry in query_library.items()]
    )

    classification_prompt = f"""
### ROLE
You are a query router for a supply chain operations analytics system. Your job is to decide whether a business user's question can be answered by one of the pre-approved query templates, or whether it needs fresh SQL generation.

### INPUT
User Question:
{user_question}

Available Verified Query Templates:
{library_descriptions}

### INSTRUCTIONS
1. Read the user question carefully and identify the analytical intent.
2. Compare the intent against each template description.
3. Match on semantic meaning, not exact wording. For example, 'out of stock' means stockout (units_on_hand = 0), 'FTZ' or 'bonded' refers to is_cbp_bonded_ftz = 1, 'late' or 'behind schedule' means Delayed, 'facilities near capacity' means high occupancy.
4. If a template genuinely answers the question, return that template ID.
5. If no template covers the question, return null for the query_id and set the route to generated.
6. Be careful about shape of answer: a question asking for row-level detail (e.g., 'show me the shipments') should NOT match a template that returns an aggregate count.

### OUTPUT
Return ONLY a valid JSON dictionary with these exact keys:
{{
  "route": "verified" or "generated",
  "query_id": "VQ1" or "VQ2" ... "VQ10" or null,
  "match_reason": "one short sentence explaining the decision"
}}
Do not include any other text.
"""

    response = llm.invoke(classification_prompt).content.strip()
    # Extract JSON from potential markdown blocks
    json_match = re.search(r'\{.*\}', response, re.DOTALL)
    if json_match:
        return json.loads(json_match.group())
    return {"route": "generated", "query_id": None, "match_reason": "Could not parse classification"}


def generate_query(user_question, schema_context):
    '''
    Generates a candidate SQL query for a novel question using the database schema.

    Parameters:
    - user_question (str): The natural language question.
    - schema_context (str): Full database schema description.

    Returns:
    - str: Candidate SQL query as a string.
    '''

    generation_prompt = f"""
### ROLE
You are a senior SQL developer specializing in supply chain operations analytics on a SQLite database.

### INPUT
User Question:
{user_question}

Database Schema (single source of truth):
{schema_context}

### INSTRUCTIONS
1. Write a single SQL query that answers the user question using only the provided schema.
2. The query must be read-only. Use SELECT (or WITH ... SELECT). Never use DROP, DELETE, UPDATE, INSERT, ALTER, or TRUNCATE.
3. Use only the tables and columns listed in the schema. Do not invent columns.
4. Resolve named entities using warehouse_name or warehouse_id where relevant (for example, 'Dallas' maps to WH_DFW_01, 'Chicago' maps to WH_ORD_01).
5. Ensure the query is SQLite compatible.
6. In SQLite, never subtract DATE() or date columns directly (e.g. DATE(a)-DATE(b)) — it silently returns 0; always use julianday(a)-julianday(b) for day differences.
7. Alias every numeric column with a suffix that states its unit, so the result is self-describing. Use _usd for dollar amounts, _pct or _percent for percentages, _count for counts, _hours for hour values, and _days for day values. Avoid bare aliases like "value", "amount", or "total".

### OUTPUT
Return ONLY the SQL query, with no markdown code blocks, no comments, and no explanation.
"""

    sql = llm.invoke(generation_prompt).content.strip()

    # Strip markdown fences if present
    # Remove Markdown code fences (```sql ... ```) and extra whitespace from the extracted SQL
    sql = re.sub(r'^```sql\s*|\s*```$', '', sql, flags=re.IGNORECASE | re.MULTILINE).strip()

    # Remove generic Markdown code fences (``` ... ```) and extra whitespace
    sql = re.sub(r'^```\s*|\s*```$', '', sql, flags=re.MULTILINE).strip()

    return sql


def validate_query(user_question, candidate_sql, db_connection, query_library, query_id=None):

    # Store the validation result; query is considered failed by default
    result = {
        'passed': False,
        'failed_check': None,
        'details': '',
        'relevance_confidence': None
    }


    # ============================================================
    # CHECK 1: READ-ONLY SHAPE CHECK
    # Make sure the query is safe and contains only read operations.
    # ============================================================

    sql_upper = candidate_sql.upper().strip()

    forbidden_keywords = [
        'DROP', 'DELETE', 'UPDATE', 'INSERT',
        'ALTER', 'TRUNCATE', 'REPLACE', 'ATTACH'
    ]

    # Query must start with SELECT or WITH
    if not (sql_upper.startswith('SELECT') or sql_upper.startswith('WITH')):
        result['failed_check'] = 'read_only_shape'
        result['details'] = 'Query must start with SELECT or WITH'
        return result

    # Block forbidden SQL operations
    for kw in forbidden_keywords:
        if re.search(r'\b' + kw + r'\b', sql_upper):
            result['failed_check'] = 'read_only_shape'
            result['details'] = f'Forbidden keyword detected: {kw}'
            return result

    # Allow only one SQL statement
    if ';' in candidate_sql.rstrip(';').rstrip():
        result['failed_check'] = 'read_only_shape'
        result['details'] = 'Multiple statements are not allowed'
        return result


    # ============================================================
    # CHECK 2: SCHEMA CONFORMANCE CHECK
    # Make sure the query uses valid tables and columns.
    # ============================================================

    cur = db_connection.cursor()

    # Get all real tables from the database
    real_tables = [
        r[0]
        for r in cur.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    ]

    # Get all real columns from those tables
    real_columns = set()

    for t in real_tables:
        for col_info in cur.execute(
            f"PRAGMA table_info({t})"
        ).fetchall():
            real_columns.add(col_info[1].lower())

    # Parse the SQL
    parsed = sqlparse.parse(candidate_sql)[0]

    # Extract identifiers used in the SQL
    tokens = [
        str(t).strip().lower()
        for t in parsed.flatten()
        if t.ttype is None or 'Name' in str(t.ttype)
    ]

    referenced_identifiers = re.findall(
        r'\b[a-z_][a-z0-9_]*\b',
        candidate_sql.lower()
    )

    # SQL keywords that should not be treated as table/column names
    sql_keywords = {
        'select', 'from', 'where', 'and', 'or', 'group', 'by',
        'order', 'having', 'limit', 'join', 'on', 'as', 'case',
        'when', 'then', 'else', 'end', 'sum', 'count', 'avg',
        'min', 'max', 'round', 'desc', 'asc', 'left', 'right',
        'inner', 'outer', 'distinct', 'null', 'is', 'not', 'in',
        'like', 'with', 'union', 'all', 'between', 'coalesce'
    }

    # Find identifiers that are not known tables, columns, or keywords
    unknown = [
        tok for tok in referenced_identifiers
        if tok not in sql_keywords
        and tok not in real_columns
        and tok not in real_tables
        and not tok.isdigit()
        and tok not in ('w', 'i', 's', 'c', 'p')
    ]


    # ============================================================
    # CHECK 3: PARSE-AND-PLAN DRY RUN
    # Use EXPLAIN to confirm that the SQL can be parsed and planned.
    # ============================================================

    try:
        cur.execute(f"EXPLAIN {candidate_sql}")
        cur.fetchall()

    except sqlite3.Error as e:
        result['failed_check'] = 'parse_plan_dry_run'
        result['details'] = f'SQL failed to parse or plan: {str(e)}'
        return result


    # ============================================================
    # CHECK 4: LLM RELEVANCE CHECK
    # Ask the LLM whether the SQL actually answers the user's question.
    # ============================================================

    # Check whether this SQL came from the verified-query library
    is_verified_track = (
        query_id is not None and query_id in query_library
    )

    # Give the evaluator the correct context for the query type
    track_context = (
        "This SQL is a pre-approved VERIFIED TEMPLATE. It is intentionally broad "
        "(e.g., it may return all regions/categories/carriers rather than filtering "
        "to just what the user asked). A separate response-generation step will "
        "filter and highlight the relevant rows afterward. Do NOT fail this query "
        "for lacking a WHERE clause that narrows to the user's specific "
        "region/category/carrier: judge only whether the underlying metric, tables, "
        "and aggregation logic match the question's intent."
        if is_verified_track else
        "This SQL was freshly generated for this specific question and should be "
        "appropriately scoped and filtered to answer it directly."
    )

    # Prompt the LLM to evaluate business relevance
    relevance_prompt = f"""
### ROLE
You are a senior data validator. Your job is to check whether a SQL query
correctly answers a business user's question about supply chain operations.

### CONTEXT
{track_context}

### INPUT
User Question: {user_question}

Candidate SQL:
{candidate_sql}

### INSTRUCTIONS
Assess whether the SQL genuinely answers what the user asked, considering:

1. Does it query the correct tables and columns?
2. Does it apply the right aggregations and groupings?
3. Does it handle the requested business definitions correctly?
4. Does it resolve named entities correctly?
5. Does it return the right shape of answer?
6. If this is a verified template, do not penalize it for returning
   a broader result set than the question's scope.

### OUTPUT
Return ONLY a JSON dictionary:
{{
  "verdict": "yes" or "no",
  "confidence": 0.0 to 1.0,
  "reason": "one short sentence"
}}
"""

    # Send the question and SQL to the evaluator LLM
    relevance_response = evaluator_llm.invoke(
        relevance_prompt
    ).content.strip()

    # Extract the JSON response from the LLM
    json_match = re.search(
        r'\{.*\}',
        relevance_response,
        re.DOTALL
    )

    if json_match:

        relevance_json = json.loads(json_match.group())

        # Store the LLM confidence score
        result['relevance_confidence'] = relevance_json.get(
            'confidence',
            0.0
        )

        # Fail if the LLM rejects the query or confidence is below 0.6
        if (
            relevance_json.get('verdict') == 'no'
            or relevance_json.get('confidence', 0.0) < 0.6
        ):
            result['failed_check'] = 'llm_relevance'
            result['details'] = (
                f"Relevance check failed: "
                f"{relevance_json.get('reason', 'unknown')}"
            )
            return result


    # ============================================================
    # ALL 4 CHECKS PASSED
    # The query is now approved for execution.
    # ============================================================

    result['passed'] = True
    result['details'] = 'All validation checks passed'

    return result


def retry_generation(user_question, failed_sql, error_message, schema_context):
    '''
    Regenerates SQL after a validation failure, feeding the error back to the LLM.

    Parameters:
    - user_question (str): The original user question.
    - failed_sql (str): The SQL that failed validation.
    - error_message (str): The specific failure reason.
    - schema_context (str): Database schema description.

    Returns:
    - str: Revised SQL as a string.
    '''

    retry_prompt = f"""
### ROLE
You are a senior SQL developer fixing a query that failed validation.

### INPUT
User Question:
{user_question}

Failed SQL:
{failed_sql}

Validation Error:
{error_message}

Database Schema:
{schema_context}

### INSTRUCTIONS
1. Fix only the specific issue identified by the validation error.
2. Preserve the original intent of the query.
3. The revised SQL must be read-only SELECT (or WITH ... SELECT).
4. Use only tables and columns from the schema.
5. Ensure the query is SQLite compatible.

### OUTPUT
Return ONLY the corrected SQL, with no markdown code blocks, no comments, and no explanation.
"""

    revised_sql = llm.invoke(retry_prompt).content.strip()

    # Remove Markdown code fences (```sql ... ```) and extra whitespace from the extracted SQL
    revised_sql = re.sub(r'^```sql\s*|\s*```$', '', revised_sql, flags=re.IGNORECASE | re.MULTILINE).strip()

    # Remove generic Markdown code fences (``` ... ```) and extra whitespace
    revised_sql = re.sub(r'^```\s*|\s*```$', '', revised_sql, flags=re.MULTILINE).strip()

    return revised_sql


def execute_query(validated_sql, db_connection):
    '''
    Executes a gate-passed SQL query and returns the result as a DataFrame.

    Parameters:
    - validated_sql (str): SQL query that has passed all validation checks.
    - db_connection: Read-only SQLite connection object.

    Returns:
    - dict: Contains 'dataframe' (pandas DataFrame), 'reasonable' (bool),
            and 'warnings' (list of warning strings).
    '''

    # Initialize the result structure with default values.
    # The DataFrame will be populated after the SQL query is executed.
    result = {
        'dataframe': None,
        'reasonable': True,
        'warnings': []
    }

    # Execute the validated SQL query and store the results in a DataFrame.
    df = pd.read_sql_query(validated_sql, db_connection)
    result['dataframe'] = df

    # Perform basic reasonableness checks on the query results.
    # These checks flag potential data-quality issues but do not stop execution.

    # Check whether the query returned any rows.
    if df.empty:
        result['warnings'].append('Query returned an empty result')

    # Check numeric columns for potentially unexpected values.
    for col in df.select_dtypes(include='number').columns:

        # Flag negative values unless the column represents a deviation or change,
        # where negative values can be valid and meaningful.
        if (df[col] < 0).any() and 'deviation' not in col.lower() and 'change' not in col.lower():
            result['warnings'].append(f'Column {col} contains negative values')

        # Check for missing (NULL/NaN) values in the numeric column.
        if df[col].isnull().any():
            null_count = df[col].isnull().sum()

            # Warn when more than 50% of the column values are missing,
            # as this may indicate a data-quality or query issue.
            if null_count > len(df) * 0.5:
                result['warnings'].append(f'Column {col} has {null_count} null values')

    return result


def generate_response(user_question, dataframe, route, query_id=None):
    '''
    Generates a focused natural language response from the query result.

    Parameters:
    - user_question (str): The original user question.
    - dataframe (pd.DataFrame): The full query result.
    - route (str): 'verified' or 'generated'.
    - query_id (str, optional): Template ID if from verified track.

    Returns:
    - str: Natural language response focused on what the user asked.
    '''

    response_prompt = f"""
### ROLE
You are a supply chain operations analyst writing a concise business response for a fulfillment or inventory question.

### INPUT
User Question: {user_question}

Query Result Data:
{dataframe.to_string()}

### INSTRUCTIONS
1. Answer the user's specific question directly. Do not dump the entire table.
2. If the user asked about a specific region, warehouse, carrier, or category, highlight only those rows.
3. Provide context from other rows only when it adds value (for example, ranking or comparison).
4. State exact numbers from the data. Do not round beyond what is shown.
5. Flag anything notable, such as a warehouse close to a capacity threshold or a carrier significantly worse than peers.
6. Use clear, professional language suitable for a fulfillment operations memo.
7. Keep the response focused. Two to four sentences for simple questions, up to a short paragraph for complex ones.
8. State the unit for every number, inferred from its column name: _usd as "$X", _pct or _percent as "X%", _count as a plain count, _hours as "X hours". Never state a bare number when the source column implies a unit.

### OUTPUT
Return ONLY the natural language response text, with no markdown headers or bullet points unless truly needed.
"""

    response = llm.invoke(response_prompt).content.strip()
    return response

# ============================================================
# WORKFLOW
# ============================================================

def run_workflow(user_question, verbose=True, report=print):
    '''
    Runs the complete query engine pipeline for a single user question.

    Parameters:
    - user_question (str): The natural language question.
    - verbose (bool): If True, reports intermediate pipeline stages.
    - report (callable): Receives each progress message (the app shows them on the page).

    Returns:
    - dict: Complete pipeline output including response, SQL, data, and log.
    '''

    db_connection = conn
    query_library = verified_query_library
    schema_context = database_schema

    log = {
        'user_question': user_question,
        'route': None,
        'query_id': None,
        'match_reason': None,
        'candidate_sql': None,
        'gate_result': None,
        'retry_used': False,
        'escalated': False,
        'executed_sql': None,
        'row_count': None,
        'confidence': None,
        'warnings': [],
        'response': None
    }

    # Step 1: Intent classification

    # run the intent classification tool
    classification = classify_intent(user_question, query_library)

    # log the output from intent classification tool
    log['route'] = classification['route']
    log['query_id'] = classification.get('query_id')
    log['match_reason'] = classification.get('match_reason')

    if verbose:
        report(f"[1] Intent Classification: route={log['route']}, query_id={log['query_id']}")
        report(f"    Reason: {log['match_reason']}")


    # Step 2: Query construction

    if log['route'] == 'verified' and log['query_id'] in query_library:
        candidate_sql = query_library[log['query_id']]['sql']
    else:
        candidate_sql = generate_query(user_question, schema_context)

    # log the chosen SQL query
    log['candidate_sql'] = candidate_sql

    # print the chosen route
    if verbose:
        report(f"[2] Query Construction: {'loaded from library' if log['route']=='verified' else 'generated fresh SQL'}")


    # Step 3: Validation gate

    gate = validate_query(user_question, candidate_sql, db_connection, query_library, log['query_id'])

    # log the validation gate output
    log['gate_result'] = gate
    log['confidence'] = gate.get('relevance_confidence')

    # print the validation gate output
    if verbose:
        report(f"[3] Validation Gate: passed={gate['passed']}, relevance_confidence={gate.get('relevance_confidence')}")
        if not gate['passed']:
            report(f"    Failed check: {gate.get('failed_check')}")
            report(f"    Details: {gate.get('details')}")


    # Step 4: Retry once on generated track if validation fails

    # if validation fail send for retry generation
    if not gate['passed'] and log['route'] == 'generated':
        if verbose:
            report(f"    Retrying: {gate['details']}")
        candidate_sql = retry_generation(user_question, candidate_sql, gate['details'], schema_context)
        log['candidate_sql'] = candidate_sql
        log['retry_used'] = True
        gate = validate_query(user_question, candidate_sql, db_connection, query_library, None)
        log['gate_result'] = gate

    # print the validation gate output of updated query
        if verbose:
            report(f" Retry Validation Gate: passed={gate['passed']}, relevance_confidence={gate.get('relevance_confidence')}")
            if not gate['passed']:
                report(f"    Retry failed check: {gate.get('failed_check')}")
                report(f"    Retry details: {gate.get('details')}")


    # Step 5: Escalate if still failing

    # log for escalation to human
    if not gate['passed']:
        log['escalated'] = True
        log['route'] = 'escalate'
        log['response'] = f"Query could not be reliably resolved. Escalated to human analyst. Failure: {gate['details']}"
        log['confidence'] = gate.get('relevance_confidence')
        if verbose:
            report(f"[!] Escalated to human: {gate['details']}")
        return {'log': log, 'dataframe': None, **log}


    # Step 6: Execute


    log['executed_sql'] = candidate_sql
    exec_result = execute_query(candidate_sql, db_connection)
    df = exec_result['dataframe']
    log['row_count'] = len(df)
    log['warnings'] = exec_result['warnings']


    # print the execution result
    if verbose:
        report(f"[4] Execute: {len(df)} rows returned")
        if exec_result['warnings']:
            report(f"    Warnings: {exec_result['warnings']}")


    # Step 7: Response generation
    response = generate_response(user_question, df, log['route'], log['query_id'])
    log['response'] = response


    # Confidence: carried directly from the validation gate's relevance check (0-1)
    log['confidence'] = gate.get('relevance_confidence')


    if verbose:
        report(f"[6] Response Generation: confidence={log['confidence']}")


    return {'log': log, 'dataframe': df, **log}


# ============================================================
# STREAMLIT HELPERS
# ============================================================

ROUTE_LABELS = {
    'verified': 'Verified',
    'generated': 'Generated',
    'escalate': 'Escalated',
}


def md_safe(text):
    '''Escapes dollar signs, which Streamlit would otherwise render as LaTeX math.'''
    return re.sub(r'(?<!\\)\$', r'\\$', str(text))


def record_audit(result):
    '''Adds one completed run to this session's audit log.'''
    log = result['log']
    gate = log['gate_result'] or {}
    st.session_state.audit_log.append({
        'timestamp_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'user_question': log['user_question'],
        'route': log['route'],
        'query_id': log['query_id'],
        'match_reason': log['match_reason'],
        'candidate_sql': log['candidate_sql'],
        'executed_sql': log['executed_sql'],
        'validation_passed': gate.get('passed'),
        'failed_check': gate.get('failed_check'),
        'validation_details': gate.get('details'),
        'retry_used': log['retry_used'],
        'escalated': log['escalated'],
        'row_count': log['row_count'],
        'confidence': log['confidence'],
        'response': log['response'],
    })


def show_result(result):
    '''Displays the answer, the data behind it and how it was produced.'''
    confidence = result['confidence']
    col1, col2, col3, col4 = st.columns(4)
    col1.metric('Route', ROUTE_LABELS.get(result['route'], result['route']))
    col2.metric('Template', result['query_id'] or '—')
    col3.metric('Confidence', '—' if confidence is None else f'{confidence:.2f}')
    col4.metric('Rows returned', '—' if result['row_count'] is None else result['row_count'])

    if result['escalated']:
        st.warning(md_safe(result['response']))
    else:
        st.success(md_safe(result['response']))

    for message in result['warnings']:
        st.warning(f'Data check: {message}')

    if result['dataframe'] is not None:
        st.subheader('Result data')
        st.dataframe(result['dataframe'], hide_index=True)
        st.download_button(
            'Download result as CSV',
            result['dataframe'].to_csv(index=False),
            file_name='query_result.csv',
            mime='text/csv',
        )

    with st.expander('Executed SQL' if result['executed_sql'] else 'Rejected SQL (not executed)'):
        st.code(result['executed_sql'] or result['candidate_sql'], language='sql')

    with st.expander('Pipeline steps'):
        st.code('\n'.join(result['steps']), language=None)


def ask(question):
    '''Runs the workflow with live progress and stores the result.'''
    steps = []
    st.session_state.last_result = None
    try:
        with st.status('Working on your question...', expanded=True) as status:
            def report(message):
                steps.append(message.strip('\n'))
                status.text(message.strip())

            result = run_workflow(question, report=report)
            status.update(label='Done', state='complete', expanded=False)
    except Exception as error:
        st.error(f'The question could not be processed ({type(error).__name__}): {md_safe(error)}')
        return
    result['steps'] = steps
    st.session_state.last_result = result
    record_audit(result)


def evaluate(ground_truth, test_results):
    '''Compares each test result with the ground truth, as in the notebook's evaluation section.'''
    evaluation_rows = []
    for i, (_, gt) in enumerate(ground_truth.iterrows()):
        tr = test_results[i]
        evaluation_rows.append({
            'Test ID': gt['test_id'],
            'Question': gt['question'],
            'Expected Route': gt['expected_route'],
            'Actual Route': tr['route'],
            'Route Match': tr['route'] == gt['expected_route'],
            'Expected Query ID': gt['expected_query_id'],
            'Actual Query ID': tr['query_id'],
            'Query ID Match': bool((
                pd.isna(gt['expected_query_id']) and
                (tr['query_id'] is None or pd.isna(tr['query_id']))
            ) or tr['query_id'] == gt['expected_query_id']),
            'Confidence': tr['confidence'],
            'Rows Returned': tr['row_count'],
            'Expected Answer': gt['expected_answer'],
            'Actual Answer': tr['response'],
        })
    evaluation_df = pd.DataFrame(evaluation_rows)
    verified = evaluation_df['Expected Route'].str.strip().str.lower() == 'verified'
    return {
        'table': evaluation_df,
        'path_accuracy': evaluation_df['Route Match'].mean() * 100,
        'query_accuracy': evaluation_df.loc[verified, 'Query ID Match'].mean() * 100,
        'average_confidence': pd.to_numeric(evaluation_df['Confidence']).mean(),
    }


# ============================================================
# STREAMLIT PAGE
# ============================================================

st.session_state.setdefault('audit_log', [])
st.session_state.setdefault('last_result', None)
st.session_state.setdefault('evaluation', None)

st.title('📦 Inventory & Fulfillment Exception Engine')
st.caption('Ask about stockouts, shipment delays, carrier performance and warehouse capacity in plain English.')

# Stop early with a clear message if something required is missing
if not db_path.exists():
    st.error('`supply_chain_ops.db` was not found. Upload it to the same folder as `app.py`.')
    st.stop()

api_key = get_setting('OPENAI_API_KEY')
api_base = get_setting('OPENAI_API_BASE') or get_setting('OPENAI_BASE_URL')
if not api_key:
    st.error('`OPENAI_API_KEY` is not set. Add it under **App settings > Secrets** in Streamlit.')
    st.stop()

# These names are used by the tool functions above, exactly as in the notebook
conn = connect_database(str(db_path))
llm, evaluator_llm = load_models(api_key, api_base)

with st.sidebar:
    st.header('How it works')
    st.markdown(
        '1. Your question is matched to a pre-approved query, or new SQL is written.\n'
        '2. The SQL must pass a validation gate.\n'
        '3. Generated SQL that fails is retried once.\n'
        '4. If it still fails, the question is escalated to an analyst.\n'
        '5. Approved SQL runs on a read-only database and the answer is written up.'
    )
    st.caption('Your question and the returned rows are sent to the OpenAI endpoint to write the answer.')

ask_tab, library_tab, data_tab, evaluation_tab, audit_tab = st.tabs(
    ['Ask a question', 'Verified queries', 'Browse data', 'Evaluation', 'Audit log']
)

with ask_tab:
    examples = [
        'Which 5 warehouses have the highest dollar value of on-hand inventory?',
        'Do our bonded warehouses run hotter on capacity than the regular ones?',
        'Which regions have an above-average stockout rate, and how many SKUs are sitting '
        'at or below reorder point in those regions?',
        "For our FTZ warehouses, what's the at-risk inventory value tied to shipments that were "
        'delayed more than 2 days, broken out by carrier?',
        "What's the average employee headcount per warehouse?",
    ]

    def use_example():
        if st.session_state.example:
            st.session_state.question = st.session_state.example

    st.selectbox('Start from an example (optional)', examples, index=None, key='example',
                 placeholder='Choose an example question', on_change=use_example)

    with st.form('question_form'):
        question = st.text_area('Your question', key='question', height=90,
                                placeholder='e.g. How many shipments are currently delayed?')
        submitted = st.form_submit_button('Get answer', type='primary')

    if submitted:
        if question.strip():
            ask(question.strip())
        else:
            st.warning('Enter a question first.')

    if st.session_state.last_result:
        st.markdown(f"**Question:** {md_safe(st.session_state.last_result['user_question'])}")
        show_result(st.session_state.last_result)

with library_tab:
    st.write(f'{len(verified_query_library)} pre-approved templates are used for recurring questions.')
    for qid, entry in verified_query_library.items():
        with st.expander(f"{qid}: {entry['description']}"):
            st.code(entry['sql'], language='sql')

with data_tab:
    table_name = st.selectbox('Table', DATA_TABLES)
    st.dataframe(pd.read_sql_query(f'SELECT * FROM {table_name} LIMIT 100', conn), hide_index=True)
    st.caption('Showing up to 100 rows.')
    with st.expander('Schema and business rules given to the model'):
        st.code(database_schema.strip(), language=None)

with evaluation_tab:
    if not test_queries_path.exists():
        st.info('Upload `test_queries.csv` next to `app.py` to run the evaluation.')
    else:
        ground_truth = pd.read_csv(test_queries_path)
        st.write(f'Runs all {len(ground_truth)} ground-truth questions through the workflow.')

        if st.button('Run evaluation'):
            progress = st.progress(0.0, text='Starting...')
            test_results = []
            try:
                for i, test_question in enumerate(ground_truth['question']):
                    progress.progress(i / len(ground_truth), text=f'Test {i + 1} of {len(ground_truth)}')
                    result = run_workflow(test_question, verbose=False)
                    record_audit(result)
                    test_results.append(result)
                st.session_state.evaluation = evaluate(ground_truth, test_results)
            except Exception as error:
                st.error(f'The evaluation stopped ({type(error).__name__}): {md_safe(error)}')
            progress.empty()

        if st.session_state.evaluation:
            evaluation = st.session_state.evaluation
            col1, col2, col3 = st.columns(3)
            col1.metric('Selected path accuracy', f"{evaluation['path_accuracy']:.1f}%")
            col2.metric('Selected query accuracy (verified only)', f"{evaluation['query_accuracy']:.1f}%")
            col3.metric('Average confidence score', f"{evaluation['average_confidence']:.2f}")
            st.dataframe(evaluation['table'], hide_index=True)
            st.caption('Accuracy covers the route and template only. Compare the two answer columns to check the figures.')

with audit_tab:
    if st.session_state.audit_log:
        audit_df = pd.DataFrame(st.session_state.audit_log)
        st.dataframe(audit_df, hide_index=True)
        st.download_button('Download audit log as CSV', audit_df.to_csv(index=False),
                           file_name='audit_log.csv', mime='text/csv')
    else:
        st.info('No questions have been asked in this session yet.')
    st.caption('The log covers this browser session only. Download it if you need to keep it.')
