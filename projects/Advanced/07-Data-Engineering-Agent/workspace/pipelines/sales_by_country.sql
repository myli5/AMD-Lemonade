-- ETL workflow: sales_by_country  (engine: duckdb)

-- step 1: stg_orders
DROP TABLE IF EXISTS "stg_orders";
CREATE TABLE "stg_orders" AS SELECT * FROM orders WHERE status = 'shipped' AND unit_price IS NOT NULL;

-- step 2: orders_enriched
DROP TABLE IF EXISTS "orders_enriched";
CREATE TABLE "orders_enriched" AS SELECT o.*, c.country FROM stg_orders o JOIN customers c ON o.customer_id = c.customer_id;

-- step 3: revenue_by_country
DROP TABLE IF EXISTS "revenue_by_country";
CREATE TABLE "revenue_by_country" AS SELECT c.country, SUM(o.quantity * o.unit_price) AS revenue, COUNT(*) AS order_count FROM orders_enriched o JOIN customers c ON o.customer_id = c.customer_id GROUP BY c.country;

-- export
COPY "revenue_by_country" TO 'C:\Users\cloud\ln-ai-dataengineering-agent\workspace\output\sales_by_country.parquet' (FORMAT parquet);
