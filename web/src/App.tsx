import { useCallback, useState } from 'react'
import './App.css'
import { SfdPanel } from './SfdPanel'

type QueryMode = 'dense' | 'fusion_cached' | 'fusion_qwen' | 'answer'

type Chunk = {
  score: number
  source_path: string
  text: string
  preview: string
}

type QueryResponse = {
  chunks: Chunk[]
  mode: string
  answer: string | null
  rewrite: Record<string, string> | null
}

/**
 * CATIA RAG 查询页：调用 FastAPI ``POST /api/query``（开发环境经 Vite 代理）。
 */
type AppTab = 'rag' | 'sfd'

/**
 * 根应用：手册 RAG 与 SFD Text-to-CAD 调试页切换。
 */
function App() {
  const [tab, setTab] = useState<AppTab>('rag')
  const [query, setQuery] = useState('')
  const [mode, setMode] = useState<QueryMode>('fusion_cached')
  const [topK, setTopK] = useState(8)
  const [dualDense, setDualDense] = useState(false)
  const [fusionQwenBothEn, setFusionQwenBothEn] = useState(false)
  const [hyde, setHyde] = useState(false)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [result, setResult] = useState<QueryResponse | null>(null)

  const onSubmit = useCallback(
    async (e: React.FormEvent) => {
      e.preventDefault()
      setError(null)
      setResult(null)
      setLoading(true)
      try {
        const res = await fetch('/api/query', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            query,
            mode,
            top_k: topK,
            per_channel_k: 20,
            fusion_top_k: 50,
            dual_dense: dualDense,
            fusion_qwen_both_en: fusionQwenBothEn,
            hyde,
          }),
        })
        const data = (await res.json().catch(() => ({}))) as
          | QueryResponse
          | { detail?: string | { detail?: string } }
        if (!res.ok) {
          const detail =
            typeof (data as { detail?: unknown }).detail === 'string'
              ? (data as { detail: string }).detail
              : res.statusText
          throw new Error(detail || `HTTP ${res.status}`)
        }
        setResult(data as QueryResponse)
      } catch (err) {
        setError(err instanceof Error ? err.message : String(err))
      } finally {
        setLoading(false)
      }
    },
    [query, mode, topK, dualDense, fusionQwenBothEn, hyde],
  )

  return (
    <div className="rag">
      <header className="rag__header">
        <h1>CATIA RAG</h1>
        <p className="rag__sub">
          离线帮助检索 + SFD 编排（开发：终端 1{' '}
          <code>python -m catia_rag.sfd.bridge_server</code>，终端 2{' '}
          <code>uvicorn api.main:app --reload --host 0.0.0.0 --port 8000</code>，终端 3{' '}
          <code>npm run dev</code>）
        </p>
        <nav className="rag__tabs" aria-label="主功能">
          <button
            type="button"
            className={tab === 'rag' ? 'rag__tab rag__tab--on' : 'rag__tab'}
            onClick={() => setTab('rag')}
          >
            手册检索
          </button>
          <button
            type="button"
            className={tab === 'sfd' ? 'rag__tab rag__tab--on' : 'rag__tab'}
            onClick={() => setTab('sfd')}
          >
            SFD Text-to-CAD
          </button>
        </nav>
      </header>

      {tab === 'sfd' && <SfdPanel />}

      {tab === 'rag' && (
        <>
      <form className="rag__form" onSubmit={onSubmit}>
        <label className="rag__label">
          检索模式
          <select
            className="rag__select"
            value={mode}
            onChange={(e) => setMode(e.target.value as QueryMode)}
          >
            <option value="dense">dense（仅向量）</option>
            <option value="fusion_cached">fusion_cached（向量+BM25+重排）</option>
            <option value="fusion_qwen">fusion_qwen（需 OPENAI_API_KEY）</option>
            <option value="answer">answer（检索+LLM 作答，需 Key）</option>
          </select>
        </label>

        <label className="rag__label">
          Top-K
          <input
            className="rag__input rag__input--num"
            type="number"
            min={1}
            max={50}
            value={topK}
            onChange={(e) => setTopK(Number(e.target.value))}
          />
        </label>

        {mode === 'fusion_qwen' && (
          <div className="rag__checks">
            <label>
              <input
                type="checkbox"
                checked={dualDense}
                onChange={(e) => setDualDense(e.target.checked)}
              />
              dual_dense
            </label>
            <label>
              <input
                type="checkbox"
                checked={fusionQwenBothEn}
                onChange={(e) => setFusionQwenBothEn(e.target.checked)}
              />
              fusion_qwen_both_en
            </label>
          </div>
        )}

        {(mode === 'fusion_cached' || mode === 'fusion_qwen') && (
          <label className="rag__check">
            <input
              type="checkbox"
              checked={hyde}
              onChange={(e) => setHyde(e.target.checked)}
            />
            HyDE 分支（需 Key）
          </label>
        )}

        <label className="rag__label rag__label--block">
          问题
          <textarea
            className="rag__textarea"
            rows={4}
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="例如：CATBaseUnknown 是什么"
            required
          />
        </label>

        <button className="rag__btn" type="submit" disabled={loading}>
          {loading ? '检索中…' : '提交'}
        </button>
      </form>

      {error && (
        <div className="rag__err" role="alert">
          {error}
        </div>
      )}

      {result && (
        <section className="rag__out">
          {result.rewrite && Object.keys(result.rewrite).length > 0 && (
            <div className="rag__rewrite">
              <strong>改写</strong>
              <pre>{JSON.stringify(result.rewrite, null, 2)}</pre>
            </div>
          )}
          {result.answer && (
            <div className="rag__answer">
              <h2>回答</h2>
              <div className="rag__answerBody">{result.answer}</div>
            </div>
          )}
          {result.chunks.length > 0 && (
            <div className="rag__chunks">
              <h2>引用片段</h2>
              <ul className="rag__chunkList">
                {result.chunks.map((c, i) => (
                  <li key={`${c.source_path}-${i}`} className="rag__chunk">
                    <div className="rag__chunkMeta">
                      <span className="rag__score">score={c.score.toFixed(4)}</span>
                      <code className="rag__path">{c.source_path}</code>
                    </div>
                    <pre className="rag__preview">{c.preview}</pre>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </section>
      )}
        </>
      )}
    </div>
  )
}

export default App
