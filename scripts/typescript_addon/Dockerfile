FROM node:20-alpine@sha256:fb4cd12c85ee03686f6af5362a0b0d56d50c58a04632e6c0fb8363f609372293
RUN npm install --global typescript@6.0.3
COPY runner.cjs /opt/runner.cjs
USER node
WORKDIR /tmp
ENTRYPOINT ["node", "/opt/runner.cjs"]
