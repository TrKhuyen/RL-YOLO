import { createContext, useContext } from 'react'
import { theme as antTheme, type ThemeConfig } from 'antd'

export type Mode = 'dark' | 'light'

// Cùng token với styles.css (:root là nền tối, [data-theme='light'] là nền sáng).
// Màu cho Ant Design và Recharts phải khai báo bằng JS vì hai thư viện này không đọc biến CSS.
const PALETTE = {
  dark: { bg: '#161c1a', surface: '#1f2725', ink: '#e3e2da', muted: '#8e948d', accent: '#9fc7b8', accentInk: '#161c1a',
    line: 'rgba(227,226,218,.14)', lineStrong: 'rgba(227,226,218,.28)', hover: 'rgba(227,226,218,.06)', ok: '#7fd1a0', bad: '#f08a80', warn: '#e6c36a' },
  light: { bg: '#f7f6f1', surface: '#ffffff', ink: '#1d2420', muted: '#5c625d', accent: '#2f6f5a', accentInk: '#ffffff',
    line: 'rgba(29,36,32,.12)', lineStrong: 'rgba(29,36,32,.26)', hover: 'rgba(29,36,32,.05)', ok: '#1f7a4a', bad: '#b8382c', warn: '#8a5a00' },
}

export const colors = (mode: Mode) => PALETTE[mode]

export function antdTheme(mode: Mode): ThemeConfig {
  const p = PALETTE[mode]
  return {
    algorithm: mode === 'dark' ? antTheme.darkAlgorithm : antTheme.defaultAlgorithm,
    token: {
      colorPrimary: p.accent, colorTextLightSolid: p.accentInk, colorBgBase: p.bg, colorBgContainer: p.surface,
      colorBgElevated: p.surface, colorTextBase: p.ink, colorBorder: p.lineStrong, colorBorderSecondary: p.line,
      colorSuccess: p.ok, colorError: p.bad, colorWarning: p.warn, borderRadius: 8, borderRadiusLG: 12,
      controlHeight: 44, fontSize: 16, fontFamily: "'Mona Sans Variable', system-ui, sans-serif",
    },
    components: { Table: { headerBg: 'transparent', rowHoverBg: p.hover }, Slider: { trackBg: p.accent, trackHoverBg: p.accent } },
  }
}

export const initialMode = (): Mode => {
  const saved = localStorage.getItem('rlyolo-theme')
  if (saved === 'dark' || saved === 'light') return saved
  return window.matchMedia?.('(prefers-color-scheme: light)').matches ? 'light' : 'dark'
}

export const ThemeContext = createContext<{ mode: Mode; toggle: () => void }>({ mode: 'dark', toggle: () => {} })
export const useThemeMode = () => useContext(ThemeContext)
/** Màu của chế độ đang dùng, cho biểu đồ Recharts. */
export const useColors = () => colors(useThemeMode().mode)
