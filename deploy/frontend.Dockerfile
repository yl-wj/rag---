FROM nginx:stable-alpine
COPY deploy/nginx.conf /etc/nginx/conf.d/default.conf
COPY app/web/assets /usr/share/nginx/html/assets
COPY app/query_process/page/chat.html /usr/share/nginx/html/index.html
COPY app/query_process/page/query_monitor.html /usr/share/nginx/html/query_monitor.html
COPY app/import_process/page/import.html /usr/share/nginx/html/import.html
# Mark gateway pages explicitly so WEB_PORT can also be 8000 or 8008.
RUN sed -i 's/<body data-page=/<body data-gateway="true" data-page=/' /usr/share/nginx/html/*.html
EXPOSE 80
HEALTHCHECK --interval=15s --timeout=5s --start-period=5s --retries=3 \
    CMD wget -q -O /dev/null http://127.0.0.1/healthz || exit 1
