BEGIN;
SET LOCAL statement_timeout = '30s';
SET LOCAL temp_file_limit = '256MB';

CREATE EXTENSION IF NOT EXISTS zhuhuan;

DO $$
DECLARE
    total_funcs int;
    immutable_cnt int;
    parallel_cnt int;
BEGIN
    SELECT count(*),
           count(*) FILTER (WHERE provolatile = 'i'),
           count(*) FILTER (WHERE proparallel = 's')
    INTO total_funcs, immutable_cnt, parallel_cnt
    FROM pg_proc
    WHERE proname LIKE 'zhuhuan_%';

    IF total_funcs <> 22 OR immutable_cnt <> 22 OR parallel_cnt <> 22 THEN
        RAISE EXCEPTION 'expected 22/22 immutable+parallel_safe funcs, got %/%/%', total_funcs, immutable_cnt, parallel_cnt;
    END IF;

    IF zhuhuan_t2s('臺灣數據庫的全文檢索') <> '台湾数据库的全文检索' THEN
        RAISE EXCEPTION 't2s conversion failed';
    END IF;
    IF zhuhuan_tw2s('軟體資料庫記憶體伺服器網路資訊') <> '软件数据库内存服务器网络信息' THEN
        RAISE EXCEPTION 'tw2s idiom conversion failed';
    END IF;
    IF zhuhuan_tsquery_text('北京数据库', '{"operator":"phrase"}') <> $q$'北京' <-> '数据库'$q$ THEN
        RAISE EXCEPTION 'phrase tsquery failed';
    END IF;
    IF zhuhuan_tsquery_text('电脑', '{"synonyms":true}') NOT LIKE '%计算机%' THEN
        RAISE EXCEPTION 'synonym tsquery failed';
    END IF;
    IF zhuhuan_bm25f_doc('{"title":"人工智能数据库","body":"天气"}'::jsonb, '{"title":3,"body":1}'::jsonb, '人工智能数据库')
       <= zhuhuan_bm25f_doc('{"title":"天气","body":"人工智能数据库"}'::jsonb, '{"title":3,"body":1}'::jsonb, '人工智能数据库') THEN
        RAISE EXCEPTION 'bm25f weighting failed';
    END IF;
    IF (zhuhuan_bm25_explain('人工智能与全文检索数据库调优', '人工智能数据库', 100.0)->>'score')::float8 <= 0 THEN
        RAISE EXCEPTION 'bm25_explain failed';
    END IF;
END $$;

COMMIT;
