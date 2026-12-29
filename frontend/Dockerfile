# build frontend puis serve via nginx
FROM node:22-alpine AS build
WORKDIR /app
COPY package*.json ./
RUN npm ci
COPY . .
# lue par vite au build, elle finit dans le js servi : la limiter a son origine chez MapTiler
ARG VITE_MAPTILER_KEY=
RUN npm run build

FROM nginx:alpine
COPY --from=build /app/dist /usr/share/nginx/html
COPY nginx.conf /etc/nginx/conf.d/default.conf
EXPOSE 80
