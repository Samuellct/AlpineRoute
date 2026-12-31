// une erreur d'affichage reste dans son coin : le reste de l'ecran continue de marcher
import { Component, type ErrorInfo, type ReactNode } from 'react'
import { t } from '../i18n'

interface Props {
  children: ReactNode
  className?: string
  resetKey?: unknown   // un nouveau resultat redonne sa chance a la partie en panne
}

export default class ErrorBoundary extends Component<Props, { failed: boolean; key: unknown }> {
  state = { failed: false, key: this.props.resetKey }

  static getDerivedStateFromError() {
    return { failed: true }
  }

  static getDerivedStateFromProps(props: Props, state: { failed: boolean; key: unknown }) {
    return props.resetKey === state.key ? null : { failed: false, key: props.resetKey }
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error(error, info.componentStack)
  }

  render() {
    if (!this.state.failed) return this.props.children
    return (
      <div role="alert" className={`text-xs text-alert-ink bg-alert-tint rounded p-2 flex flex-col items-start gap-2 ${this.props.className ?? ''}`}>
        {t('errors.display')}
        <button onClick={() => location.reload()} className="underline cursor-pointer">{t('common.reload')}</button>
      </div>
    )
  }
}
