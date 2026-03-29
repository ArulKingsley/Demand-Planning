# Stage 1: Build
FROM node:20-alpine AS builder

WORKDIR /app

# Copy package descriptors first to maximize Docker layer caching
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci

# Copy the rest of the frontend source
COPY frontend/ .

# Inject base API URL at build time if needed
# ENV VITE_API_URL=http://localhost:8000
RUN npm run build

# Stage 2: Serve
FROM nginx:alpine

# Copy the custom Nginx config for routing
COPY nginx.conf /etc/nginx/conf.d/default.conf

# Copy the static assets from the builder
COPY --from=builder /app/dist /usr/share/nginx/html

EXPOSE 80

CMD ["nginx", "-g", "daemon off;"]
