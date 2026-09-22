# --- стадия сборки -----------------------------------------------------------
# Теги закреплены до патча: с плавающими `node:22-alpine` и `nginx:alpine`
# образ, собранный жюри через две недели, отличается от проверенного нами.
FROM node:22.23.2-alpine AS build
WORKDIR /app
COPY package.json package-lock.json* ./
# Только `npm ci`, без запасного `npm install`: lock-файл лежит в репозитории,
# и если он разошёлся с package.json, сборка обязана упасть здесь, а не молча
# собрать дерево зависимостей, которого никто не проверял.
RUN npm ci --no-audit --no-fund
COPY . .
RUN npm run build

# --- отдача статики ----------------------------------------------------------
FROM nginx:1.31.6-alpine
COPY --from=build /app/dist /usr/share/nginx/html
COPY nginx.conf /etc/nginx/conf.d/default.conf
EXPOSE 80
CMD ["nginx", "-g", "daemon off;"]
