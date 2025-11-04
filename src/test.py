from retriever import ProductRetriever
pr=ProductRetriever()
test = {"name": "MLB Cincinnati Reds T Shirt Size XL", "item_description": "No description yet", "category_name": "Men/Tops/T-shirts"}

pr.retrieve(test)