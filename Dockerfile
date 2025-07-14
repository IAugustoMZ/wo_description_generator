FROM python:3.11

# image maintainer
LABEL maintainer="Icaro Zelioli"

# install and update pip
RUN pip install --upgrade pip

# defines the working directory
WORKDIR /app

# copy the requirements file into the container
# and install the dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# create the api folder and use it for volume mounting
VOLUME /app

# expose the port 8002
EXPOSE 8002