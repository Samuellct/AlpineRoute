// suivi du calcul demande : monte au-dessus des onglets, un seul a la fois
import { useEffect } from 'react'
import { useApp } from '../context'
import { calculateRouteAsync, errorText, subscribeProgress } from '../api'

export function useCalculation() {
  const { state, dispatch } = useApp()
  const { calcId, calcInput } = state
  const running = state.calcStatus === 'running'

  useEffect(() => {
    if (!running || !calcInput) return
    const abort = new AbortController()
    let unsubscribe = () => {}
    const start = async () => {
      try {
        const jobId = await calculateRouteAsync(calcInput, abort.signal)
        if (abort.signal.aborted) return
        unsubscribe = subscribeProgress(jobId, msg => {
          if (msg.status === 'completed' && msg.result) dispatch({ type: 'CALC_DONE', calcId, result: msg.result })
          else if (msg.status === 'error') dispatch({ type: 'CALC_ERROR', calcId, message: msg.message })
          else dispatch({ type: 'CALC_PROGRESS', calcId, progress: msg.progress, step: msg.step })
        }, message => dispatch({ type: 'CALC_ERROR', calcId, message }))
      } catch (e) {
        if (!abort.signal.aborted) dispatch({ type: 'CALC_ERROR', calcId, message: errorText(e) })
      }
    }
    // au tour suivant : le double montage de StrictMode n'envoie pas deux calculs
    const timer = setTimeout(start, 0)
    return () => {
      clearTimeout(timer)
      abort.abort()
      unsubscribe()
    }
  }, [running, calcId, calcInput, dispatch])
}
