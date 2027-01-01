// a importer dans tout fichier qui affiche un texte de fr.more.json ; check:terms le controle
import { texts } from './i18n'
import more from './locales/fr.more.json'

Object.assign(texts, more)
