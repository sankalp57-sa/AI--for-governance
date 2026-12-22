/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,jsx,ts,tsx}'],
  theme: {
    extend: {
      colors: {
        civic: {
          navy: '#003B99',
          royal: '#0041A8',
          royalHover: '#0A4FBE',
          sky: '#38BDF8',
          canvas: '#F4F6FA',
          border: '#E5E9F2',
        },
      },
      fontFamily: {
        sans: ['Inter', 'system-ui', '-apple-system', 'Segoe UI', 'Roboto', 'sans-serif'],
      },
    },
  },
  plugins: [],
}
