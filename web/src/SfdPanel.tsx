import { useCallback, useState } from 'react'

type ContextHit = {
  score: number
  catia_id: string
  entity_group: string
  semantic_text: string
  coordinate: number | null
}

type OrchestrateResponse = {
  user_query: string
  available_refs: string[]
  plan_steps: Record<string, unknown>[]
  manual_chunks: Record<string, unknown>[]
  context_hits: Record<string, unknown>[]
  execute: Record<string, unknown> | null
  replan_attempts: number
  diagnostics: string[]
}

const SAMPLE_EXPORT = `{
  "session_meta": { "project_name": "Demo", "export_time": "2026-01-01T00:00:00Z", "active_grid_system": "Main" },
  "grid_dictionary": {
    "decks": [{ "id": "Grid:Deck_03", "name": "Third Deck", "coord_z": 12000.0, "unit": "mm" }]
  },
  "semantic_aliases": { "三号甲板": "Grid:Deck_03" }
}`

/**
 * SFD（结构功能设计）面板：B 路上下文检索与编排接口调试。
 * 依赖后端 ``/api/sfd/*``；编排另需本机 SFD Bridge（默认 8765）与 ``OPENAI_API_KEY``。
 */
export function SfdPanel() {
  const [ctxQuery, setCtxQuery] = useState('10号肋位 甲板')
  const [ctxHits, setCtxHits] = useState<ContextHit[] | null>(null)
  const [ctxLoading, setCtxLoading] = useState(false)

  const [orchQuery, setOrchQuery] = useState('初始化 SFD 并在三号甲板上创建钢板面板')
  const [exportJson, setExportJson] = useState(SAMPLE_EXPORT)
  const [maxReplan, setMaxReplan] = useState(3)
  const [orchResult, setOrchResult] = useState<OrchestrateResponse | null>(null)
  const [orchLoading, setOrchLoading] = useState(false)

  const [err, setErr] = useState<string | null>(null)

  const onContextSearch = useCallback(async (e: React.FormEvent) => {
    e.preventDefault()
    setErr(null)
    setCtxHits(null)
    setCtxLoading(true)
    try {
      const res = await fetch('/api/sfd/context/search', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: ctxQuery, top_k: 8 }),
      })
      const data = await res.json().catch(() => ({}))
      if (!res.ok) {
        const d = (data as { detail?: string }).detail
        throw new Error(typeof d === 'string' ? d : res.statusText)
      }
      setCtxHits((data as { hits: ContextHit[] }).hits ?? [])
    } catch (er) {
      setErr(er instanceof Error ? er.message : String(er))
    } finally {
      setCtxLoading(false)
    }
  }, [ctxQuery])

  const onOrchestrate = useCallback(
    async (e: React.FormEvent) => {
      e.preventDefault()
      setErr(null)
      setOrchResult(null)
      setOrchLoading(true)
      try {
        let exportObj: Record<string, unknown> | null = null
        const raw = exportJson.trim()
        if (raw) {
          exportObj = JSON.parse(raw) as Record<string, unknown>
        }
        const res = await fetch('/api/sfd/orchestrate', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            user_query: orchQuery,
            export_json: exportObj,
            max_replan: maxReplan,
          }),
        })
        const data = await res.json().catch(() => ({}))
        if (!res.ok) {
          const d = (data as { detail?: string }).detail
          throw new Error(typeof d === 'string' ? d : res.statusText)
        }
        setOrchResult(data as OrchestrateResponse)
      } catch (er) {
        setErr(er instanceof Error ? er.message : String(er))
      } finally {
        setOrchLoading(false)
      }
    },
    [orchQuery, exportJson, maxReplan],
  )

  return (
    <div className="sfd">
      <p className="rag__sub">
        B 路需先对{' '}
        <code>sample_data/export_grid_index.sample.json</code> 执行{' '}
        <code>python -m catia_rag.sfd.context_cli ingest …</code>。编排需另开 Bridge：
        <code> python -m catia_rag.sfd.bridge_server</code> 与有效的{' '}
        <code>OPENAI_API_KEY</code>。
      </p>

      <form className="rag__form" onSubmit={onContextSearch}>
        <h2 className="sfd__h2">网格上下文检索</h2>
        <label className="rag__label rag__label--block">
          查询
          <textarea
            className="rag__textarea"
            rows={2}
            value={ctxQuery}
            onChange={(e) => setCtxQuery(e.target.value)}
            required
          />
        </label>
        <button className="rag__btn" type="submit" disabled={ctxLoading}>
          {ctxLoading ? '检索中…' : 'POST /api/sfd/context/search'}
        </button>
      </form>

      {ctxHits && ctxHits.length > 0 && (
        <ul className="rag__chunkList">
          {ctxHits.map((h, i) => (
            <li key={`${h.catia_id}-${i}`} className="rag__chunk">
              <code>{h.catia_id}</code> · score={h.score.toFixed(4)}
              <pre className="rag__preview">{h.semantic_text}</pre>
            </li>
          ))}
        </ul>
      )}
      {ctxHits && ctxHits.length === 0 && !ctxLoading && (
        <p className="rag__sub">无命中（集合未建或查询不匹配）。</p>
      )}

      <form className="rag__form" style={{ marginTop: '1.5rem' }} onSubmit={onOrchestrate}>
        <h2 className="sfd__h2">Text-to-SFD 编排</h2>
        <label className="rag__label rag__label--block">
          用户目标
          <textarea
            className="rag__textarea"
            rows={3}
            value={orchQuery}
            onChange={(e) => setOrchQuery(e.target.value)}
            required
          />
        </label>
        <label className="rag__label rag__label--block">
          ExportGridIndex JSON（可选，注入 Available refs）
          <textarea
            className="rag__textarea"
            rows={8}
            value={exportJson}
            onChange={(e) => setExportJson(e.target.value)}
            spellCheck={false}
          />
        </label>
        <label className="rag__label">
          max_replan
          <input
            className="rag__input rag__input--num"
            type="number"
            min={0}
            max={10}
            value={maxReplan}
            onChange={(e) => setMaxReplan(Number(e.target.value))}
          />
        </label>
        <button className="rag__btn" type="submit" disabled={orchLoading}>
          {orchLoading ? '编排中…' : 'POST /api/sfd/orchestrate'}
        </button>
      </form>

      {orchResult && (
        <section className="rag__out">
          <h2>编排结果</h2>
          <pre className="rag__rewrite">{JSON.stringify(orchResult, null, 2)}</pre>
        </section>
      )}

      {err && (
        <div className="rag__err" role="alert">
          {err}
        </div>
      )}
    </div>
  )
}
