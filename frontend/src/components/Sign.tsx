// panneau triangulaire : les degres d'un passage, ou un point d'interrogation
import { sign } from '../design/icons.json'
import Icon from './Icon'

export default function Sign({ deg }: { deg?: number }) {
  const unknown = deg === undefined
  return (
    <span className={`sign ${unknown ? 'ask-sign' : ''}`} aria-hidden="true">
      <Icon icon={sign} size={unknown ? 24 : 38} /><Icon icon={sign} size={unknown ? 17 : 29} />
      <b>{unknown ? '?' : `${deg}°`}</b>
    </span>
  )
}
