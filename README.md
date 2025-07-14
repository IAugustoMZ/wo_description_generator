# 🛠️ Work Order Data Generator

This app generates synthetic work order data for testing purposes, specifically for industrial equipment maintenance scenarios.

![alt text](image.png)

## Features

- **Customizable Settings:**  
    - Equipment Category (e.g., Rotating, Mechanical, Electrical, etc.)
    - Equipment Class (e.g., Compressors, Blowers and Fans, Electric Motors, etc.)
    - Failure Mode (e.g., Abnormal instrument reading, Breakdown, Erratic output, etc.)
    - Number of Work Orders to Generate

- **Generated Work Order Details:**  
    - Description based on selected equipment and failure mode
    - Generation time display
    - List of required spare parts

- **Data Persistence:**  
    - Generated work orders are saved to the database

## Example Output

> **Generated Work Order Description:**  
> Compressor C-101A is showing abnormal instrument readings, likely caused by bearing wear, resulting in unusual vibration, requiring inspection and possible replacement of the bearing to restore normal operation.

**Spare Parts:**
- Bearings
- Lubrication Oil
- Seals
- Vibration Mounts
- Sensors
- Shaft

## Usage

1. Select the desired equipment category, class, and failure mode from the dropdown menus.
2. Specify the number of work orders to generate.
3. Click **Generate Work Orders**.
4. View the generated work order description, generation time, and required spare parts.


### Quick Start

1. **Clone the repository** and navigate to the project directory.

2. **Set your GROQ API key** in the `docker-compose.yml` file:
    ```yaml
    environment:
      - GROQ_API_KEY=your_groq_api_key_here
    ```

3. **Build and start the app** using Docker Compose:
    ```sh
    docker-compose up --build
    ```

4. **Access the app** in your browser at [http://localhost:8002](http://localhost:8002).

### Example `docker-compose.yml`

```yaml
services:
  wo_generator_app:
    image: wo_generator_app:latest
    build:
      context: .
      dockerfile: Dockerfile
    container_name: wo_generator_app_container
    ports:
      - "8002:8002"
    volumes:
      - ./app:/app
    environment:
      - GROQ_API_KEY=your_groq_api_key_here
    command: ["streamlit", "run", "app.py", "--server.port=8002", "--server.address=0.0.0.0"]
```

> **Note:** Replace `your_groq_api_key_here` with your own GROQ API key.
