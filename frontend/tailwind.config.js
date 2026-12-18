/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        etcs: {
          bg: "#03101f",
          panel: "#08182b",
          card: "#0d223a",
          border: "#1c3857",
        },
      },
    },
  },
  plugins: [],
};