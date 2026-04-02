from flask import Flask, jsonify
import csv

app = Flask(__name__)

# Test route
@app.route('/')
def home():
    return "Working"

# API route
@app.route('/api/data')
def get_data():
    data = []
    
    try:
        with open('data.csv', mode='r') as file:
            reader = csv.DictReader(file)
            for row in reader:
                data.append(row)
        return jsonify(data)
    
    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == '__main__':
    app.run(debug=True)